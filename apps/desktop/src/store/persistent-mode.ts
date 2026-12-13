import { atom } from 'nanostores'

import { gatewayRouteState } from '@/store/gateway'
import { $gatewaySocketStates } from '@/store/gateway-socket-states'
import { isSessionOwnerRoute, type SessionOwnerScope } from '@/store/session-request-router'
import { $sessionStates } from '@/store/session-states'

export type PersistentRequester = (method: string, params?: Record<string, unknown>) => Promise<unknown>

/** The chat a switch belongs to: the owner connection, the profile and the runtime session. */
export interface PersistentChat {
  connectionId: string
  profile: string
  sessionId: string
  /** The Desktop (registry) profile whose socket carries this chat's requests, when it differs from the wire
   *  `profile` (a pooled tile remapped to another backend profile); used only to watch that socket. */
  socketProfile?: string
}

/** Each chat's Persistent switch exactly as its owner last reported it (`config.get persistent_reasoning`):
 *  `true` / `false`, or `null` when the chat's route does not offer it or the owner does not know the key
 *  (official and older gateways refuse it). Absent: not asked yet, or the owner's connection dropped since.
 *  The owner holds the switch in memory only; nothing here is persisted. */
export const $persistentByChat = atom<Record<string, boolean | null>>({})

/** Runtime session id -> the chat key its surfaces read (the composer pill knows only the session). */
export const $persistentChatOf = atom<Record<string, string>>({})

// Per chat: the newest read or write (a reply lands only if it is still the newest), the newest write, and
// the writes in flight (a read never lands while one is: the write's answer is the owner's newer word).
const latest = new Map<string, number>()
const latestWrite = new Map<string, number>()
const writing = new Map<string, number>()
const watched = new Map<string, { chat: PersistentChat; request: PersistentRequester }>()

/** The chat a request to *owner* (a session's captured destination) belongs to, the way the tile menus name it:
 *  an explicit route is its connection, its backend target profile on the wire and its own registry profile
 *  for the socket; any other owner is the window's active connection and profile (*ambient*). */
export function persistentChatForOwner(
  owner: SessionOwnerScope | undefined,
  ambient: { connectionId: string; profile: string },
  sessionId: string
): PersistentChat {
  if (owner && isSessionOwnerRoute(owner)) {
    return {
      connectionId: owner.connectionId,
      profile: owner.targetProfile || owner.profile,
      sessionId,
      socketProfile: owner.profile
    }
  }

  return { ...ambient, sessionId }
}

export function persistentChatKey(chat: PersistentChat): string {
  return JSON.stringify([chat.connectionId, chat.profile.trim() || 'default', chat.sessionId])
}

function stamp(key: string): number {
  const next = (latest.get(key) ?? 0) + 1
  latest.set(key, next)

  return next
}

function put(key: string, value: boolean | null): void {
  $persistentByChat.set({ ...$persistentByChat.get(), [key]: value })
}

function params(chat: PersistentChat, extra: Record<string, unknown>): Record<string, unknown> {
  const name = chat.profile.trim()

  return { key: 'persistent_reasoning', session_id: chat.sessionId, ...extra, ...(name ? { profile: name } : {}) }
}

function reported(value: unknown): boolean | null {
  return typeof value === 'boolean' ? value : null
}

/** Ask the chat's owner. Only the newest read or write of a chat lands, and only on that chat. */
export async function syncPersistent(request: PersistentRequester, chat: PersistentChat): Promise<void> {
  const key = persistentChatKey(chat)
  const mine = stamp(key)
  let on: boolean | null

  try {
    on = reported(((await request('config.get', params(chat, {}))) as { value?: unknown })?.value)
  } catch {
    on = null
  }

  if (latest.get(key) === mine && !writing.get(key)) {
    put(key, on)
  }
}

/** Ask the chat's owner now, and again after each turn of the chat ends, after an accepted model or effort
 *  change and after its connection comes back (a restarted owner has the switch off). */
export function watchPersistent(request: PersistentRequester, chat: PersistentChat): Promise<void> {
  const key = persistentChatKey(chat)
  watched.set(key, { chat, request })
  $persistentChatOf.set({ ...$persistentChatOf.get(), [chat.sessionId]: key })

  return syncPersistent(request, chat)
}

/** Re-read every watched chat of this session from its owner. */
export function refreshPersistent(sessionId: string): void {
  for (const { chat, request } of watched.values()) {
    if (chat.sessionId === sessionId) {
      void syncPersistent(request, chat)
    }
  }
}

/** Flip one chat's switch. The reply is the owner's word and wins over any read that started before it landed;
 *  a refused write re-reads the owner instead of guessing. */
export async function setPersistent(
  request: PersistentRequester,
  chat: PersistentChat,
  on: boolean
): Promise<boolean> {
  const key = persistentChatKey(chat)
  const write = (latestWrite.get(key) ?? 0) + 1
  latestWrite.set(key, write)
  stamp(key)
  writing.set(key, (writing.get(key) ?? 0) + 1)
  put(key, on)
  let refused = false

  try {
    const result = (await request('config.set', params(chat, { value: on }))) as { value?: unknown }

    if (latestWrite.get(key) === write) {
      stamp(key)
      put(key, reported(result?.value))
    }
  } catch {
    refused = true
  } finally {
    writing.set(key, (writing.get(key) ?? 1) - 1)
  }

  if (refused && latestWrite.get(key) === write) {
    await syncPersistent(request, chat)
  }

  return !refused
}

/** Whether a session's surfaces show Persistent: only when its owner said it is on. */
export function persistentShown(
  byChat: Record<string, boolean | null>,
  chatOf: Record<string, string>,
  sessionId: null | string
): boolean {
  const key = sessionId ? chatOf[sessionId] : undefined

  return key !== undefined && byChat[key] === true
}

/** Forget one chat's value and advance its stamps: a reply still on its way cannot bring it back. */
function forgetChat(key: string): void {
  stamp(key)
  latestWrite.set(key, (latestWrite.get(key) ?? 0) + 1)
  const next = { ...$persistentByChat.get() }
  delete next[key]
  $persistentByChat.set(next)
}

let seen: Record<string, string> = {}

// A turn ending (or failing), an accepted model or effort change: the owner may have turned the switch off.
$sessionStates.listen(states => {
  const next: Record<string, string> = {}

  for (const [sessionId, state] of Object.entries(states)) {
    next[sessionId] = JSON.stringify([state.busy, state.model, state.reasoningEffort, state.storedSessionId])
    const before = seen[sessionId]

    if (before !== undefined && before !== next[sessionId] && !state.busy) {
      refreshPersistent(sessionId)
    }
  }

  seen = next
})

const ownerOpen = new Map<string, boolean>()

// Any owner's socket, active or pooled (a tile's gateway too), dropped or came back: a dropped owner's values
// are forgotten, and a returning owner is asked again (a restarted owner starts with every switch off).
$gatewaySocketStates.listen(() => {
  for (const [key, { chat, request }] of watched) {
    const open = gatewayRouteState(chat.connectionId || null, chat.socketProfile ?? chat.profile).open
    const was = ownerOpen.get(key)
    ownerOpen.set(key, open)

    if (!open && was !== false) {
      forgetChat(key)
    } else if (open && was === false) {
      void syncPersistent(request, chat)
    }
  }
})
