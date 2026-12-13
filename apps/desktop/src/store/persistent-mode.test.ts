import { afterEach, describe, expect, it, vi } from 'vitest'

// Which owner sockets are open: the store asks `gatewayRouteState` on every socket-state notification.
const sockets = vi.hoisted(() => ({ open: new Set<string>() }))

vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<typeof import('@/store/gateway')>()),
  gatewayRouteState: (connectionId: null | string, profile: string) => ({
    gateway: null,
    key: String(connectionId),
    open: sockets.open.has(connectionId ?? '') || sockets.open.has(`${connectionId}|${profile}`)
  })
}))

import {
  $persistentByChat,
  $persistentChatOf,
  type PersistentChat,
  persistentChatForOwner,
  persistentChatKey,
  persistentShown,
  setPersistent,
  syncPersistent,
  watchPersistent
} from './persistent-mode'
import { noteGatewaySocketState } from './gateway-socket-states'
import { $sessionStates } from './session-states'

// The chat's owner holds the switch (`config.get` / `config.set persistent_reasoning`, in memory only);
// Desktop shows exactly what that owner last said, per connection + profile + runtime session.
const chat = (sessionId: string, connectionId = 'local', profile = 'default'): PersistentChat => ({
  connectionId,
  profile,
  sessionId
})

const value = (c: PersistentChat) => $persistentByChat.get()[persistentChatKey(c)]

function deferred() {
  let resolve!: (answer: unknown) => void
  const promise = new Promise<unknown>(ok => {
    resolve = ok
  })

  return { promise, resolve }
}

afterEach(() => {
  $persistentByChat.set({})
  $persistentChatOf.set({})
  $sessionStates.set({})
})

describe('the Persistent store', () => {
  it('hides the switch when the owner answers null or does not know the key', async () => {
    await syncPersistent(async () => ({ value: null }), chat('a'))
    await syncPersistent(async () => {
      throw new Error('invalid_params')
    }, chat('b'))
    await syncPersistent(async () => ({ value: false }), chat('c'))

    expect([value(chat('a')), value(chat('b')), value(chat('c'))]).toEqual([null, null, false])
  })

  it('keeps chats of different connections and profiles apart, even with one runtime id', async () => {
    await syncPersistent(async () => ({ value: true }), chat('same', 'local'))
    await syncPersistent(async () => ({ value: false }), chat('same', 'remote'))
    await syncPersistent(async () => ({ value: null }), chat('same', 'local', 'work'))

    expect(value(chat('same', 'local'))).toBe(true)
    expect(value(chat('same', 'remote'))).toBe(false)
    expect(value(chat('same', 'local', 'work'))).toBeNull()
  })

  it('switches only the asked chat, and sends only that chat', async () => {
    const request = vi.fn(async (_method: string, _params?: Record<string, unknown>) => ({ value: true }))
    await syncPersistent(async () => ({ value: false }), chat('b'))

    expect(await setPersistent(request, chat('a', 'local', 'work'), true)).toBe(true)

    expect(request).toHaveBeenCalledWith('config.set', {
      key: 'persistent_reasoning',
      profile: 'work',
      session_id: 'a',
      value: true
    })
    expect(value(chat('a', 'local', 'work'))).toBe(true)
    expect(value(chat('b'))).toBe(false)
  })

  it('re-reads the owner after a refused write instead of guessing', async () => {
    const request = async (method: string) => {
      if (method === 'config.set') {
        throw new Error('persistent_unavailable')
      }

      return { value: null }
    }

    expect(await setPersistent(request, chat('a'), true)).toBe(false)
    expect(value(chat('a'))).toBeNull()
  })

  it('ignores a read that a newer write overtook', async () => {
    const slow = deferred()
    const pending = syncPersistent(() => slow.promise, chat('a'))
    await setPersistent(async () => ({ value: true }), chat('a'), true)

    slow.resolve({ value: false })
    await pending

    expect(value(chat('a'))).toBe(true)
  })

  it('asks the owner again when a turn of the chat ends, and forgets a dropped connection', async () => {
    let answer = true
    const request = vi.fn(async () => ({ value: answer }))
    const own = chat('a', '') // the active connection, as the primary surface names it
    await watchPersistent(request, own)
    expect(persistentShown($persistentByChat.get(), $persistentChatOf.get(), 'a')).toBe(true)

    $sessionStates.set({ a: { busy: true, model: 'gpt-a', reasoningEffort: 'high', storedSessionId: 's' } as never })
    answer = false // the owner turned it off (a rejected request, a restart)
    $sessionStates.set({ a: { busy: false, model: 'gpt-a', reasoningEffort: 'high', storedSessionId: 's' } as never })
    await vi.waitFor(() => expect(value(own)).toBe(false))

    noteGatewaySocketState() // the owner's socket is not open: its chat is forgotten
    expect(value(own)).toBeUndefined()
    expect(persistentShown($persistentByChat.get(), $persistentChatOf.get(), 'a')).toBe(false)

    answer = true
    sockets.open.add('')
    noteGatewaySocketState() // the owner's socket is back: asked again
    await vi.waitFor(() => expect(value(own)).toBe(true))
    sockets.open.delete('')
    noteGatewaySocketState()
  })

  it("lets a write's answer win over a read that started while the write was out", async () => {
    const slowWrite = deferred()
    const slowRead = deferred()
    const writing = setPersistent(() => slowWrite.promise, chat('a'), true)
    const reading = syncPersistent(() => slowRead.promise, chat('a')) // a refresh while switching on

    slowWrite.resolve({ value: true })
    await writing
    slowRead.resolve({ value: false }) // the owner's state before the write landed
    await reading

    expect(value(chat('a'))).toBe(true)
  })

  it('never lets a write answered after a disconnect bring a forgotten value back', async () => {
    const own = chat('w', 'gone')
    sockets.open.add('gone')
    await watchPersistent(async () => ({ value: false }), own)
    noteGatewaySocketState()

    const slowWrite = deferred()
    const writing = setPersistent(() => slowWrite.promise, own, true)
    sockets.open.delete('gone')
    noteGatewaySocketState()
    slowWrite.resolve({ value: true })
    await writing

    expect(value(own)).toBeUndefined()
  })

  it("forgets a tile's chat when its own owner drops, and a late reply cannot restore it", async () => {
    const tile = chat('t', 'conn-b') // a tile on connection B; the window's active connection is another one
    sockets.open.add('conn-b')
    await watchPersistent(async () => ({ value: true }), tile)
    noteGatewaySocketState() // B is seen open
    expect(value(tile)).toBe(true)

    const late = deferred()
    const reading = syncPersistent(() => late.promise, tile) // a read still out when B drops
    sockets.open.delete('conn-b')
    noteGatewaySocketState()
    expect(value(tile)).toBeUndefined()

    late.resolve({ value: true })
    await reading
    expect(value(tile)).toBeUndefined()
  })

  it('watches the socket a remapped tile really uses, not its wire profile', async () => {
    // A pooled tile: Desktop profile `desk` on connection `pool`, its backend target profile `target`.
    const tile = { ...chat('r', 'pool', 'target'), socketProfile: 'desk' }
    let answer = true
    sockets.open.add('pool|desk')
    await watchPersistent(async () => ({ value: answer }), tile)
    noteGatewaySocketState() // an unrelated socket event: the tile's own socket is open, nothing is forgotten
    expect(value(tile)).toBe(true)

    sockets.open.delete('pool|desk') // its real owner drops
    noteGatewaySocketState()
    expect(value(tile)).toBeUndefined()

    answer = false // a restarted owner has the switch off
    sockets.open.add('pool|desk')
    noteGatewaySocketState() // and comes back: asked again
    await vi.waitFor(() => expect(value(tile)).toBe(false))
    sockets.open.delete('pool|desk')
    noteGatewaySocketState()
  })

  it('a typed switch-on in a tile on connection B records and watches B, not the active connection A', async () => {
    const ambient = { connectionId: 'conn-a', profile: 'default' }
    const owner = { connectionId: 'conn-b', profile: 'desk-b', targetProfile: 'work' }
    const tile = persistentChatForOwner(owner, ambient, 'typed')

    expect(tile).toEqual({ connectionId: 'conn-b', profile: 'work', sessionId: 'typed', socketProfile: 'desk-b' })
    expect(persistentChatForOwner('default', ambient, 'x')).toEqual({ ...ambient, sessionId: 'x' })

    sockets.open.add('conn-a')
    sockets.open.add('conn-b|desk-b')
    await watchPersistent(async () => ({ value: true }), tile)
    noteGatewaySocketState()
    sockets.open.delete('conn-a') // the active connection drops: the tile's chat on B is untouched
    noteGatewaySocketState()
    expect(value(tile)).toBe(true)

    sockets.open.delete('conn-b|desk-b') // B drops: forgotten
    noteGatewaySocketState()
    expect(value(tile)).toBeUndefined()
  })
})
