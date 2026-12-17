import type { SessionInfo } from '@/hermes'
import type { ChatMessage } from '@/lib/chat-messages'
import { isBrowserHostedDesktop } from '@/lib/platform'
import { activeGateway, gatewayRouteState, isActivePrimary } from '@/store/gateway'
import { $gatewaySwitching } from '@/store/gateway-switch'
import { $showAllProfiles, normalizeProfileKey } from '@/store/profile'
import type { SessionProfileRoute } from '@/store/session-request-router'
import { isWatchWindow } from '@/store/windows'

import type { ClientSessionState } from '../../../types'

import {
  createPersistedDisplayTranscriptProvenance,
  hasPersistedDisplayTranscriptProvenance
} from './transcript-provenance'
import { cachedSessionRow } from './utils'

/** Return an unbound warm target's cached transcript when it already carries
 *  persisted-display authority for the listed row, or null otherwise. */
export function resolveWarmPaintMessages(
  warmAtEntry: { state: ClientSessionState } | null,
  foregroundIsTarget: boolean,
  listedStored: { _lineage_root_id?: null | string } | undefined,
  entryRestScope: Parameters<typeof createPersistedDisplayTranscriptProvenance>[0]['scope'],
  storedSessionId: string
): ChatMessage[] | null {
  if (!warmAtEntry || foregroundIsTarget || !listedStored) {
    return null
  }

  const provenance = createPersistedDisplayTranscriptProvenance({
    lineageRootId: listedStored._lineage_root_id ?? null,
    scope: entryRestScope,
    storedSessionId
  })

  return hasPersistedDisplayTranscriptProvenance(warmAtEntry.state, provenance) ? warmAtEntry.state.messages : null
}

/** Populate the draft fallback before clearing `$activeSessionId` so subscribers
 *  transition directly to a proven warm transcript without an intermediate `[]`. */
export function applyWarmEntryMessages(
  warmPaintMessages: ChatMessage[] | null,
  keepsPaintedTranscript: boolean,
  setMessages: (messages: ChatMessage[]) => void
): void {
  if (warmPaintMessages !== null) {
    setMessages(warmPaintMessages)
  } else if (!keepsPaintedTranscript) {
    setMessages([])
  }
}

/** A proven live transcript and its task tray must land together: detaching
 * the tray for a frame shrinks the dock, then lays out the transcript again.
 * Only an explicit, exact cache hit on the already open primary needs neither
 * metadata I/O nor a foreground dial. Pooled sockets need a lease, Webapp
 * refreshes its served set, and single-profile switches must re-home chrome.
 * Activation still resolves the owner again at request time. Keep gateway
 * switching out of resume-owner: queue reconciliation imports it at boot. */
export function readyLiveResumeRow(
  state: ClientSessionState | undefined,
  owner: SessionProfileRoute | undefined,
  authoritativeSnapshot: boolean | undefined
): SessionInfo | undefined {
  if (
    !state?.busy ||
    !state.storedSessionId ||
    !owner?.connectionId ||
    authoritativeSnapshot ||
    !$showAllProfiles.get() ||
    $gatewaySwitching.get() ||
    !isActivePrimary() ||
    isWatchWindow() ||
    isBrowserHostedDesktop()
  ) {
    return undefined
  }

  const row = cachedSessionRow(state.storedSessionId)
  if (
    row?.id !== state.storedSessionId ||
    row.connection_id !== owner.connectionId ||
    !row.profile ||
    normalizeProfileKey(row.profile) !== normalizeProfileKey(owner.profile) ||
    (owner.targetProfile && owner.targetProfile !== owner.profile) ||
    (row._lineage_root_id ?? null) !== state.transcriptProvenance?.lineageRootId
  ) {
    return undefined
  }

  const route = gatewayRouteState(owner.connectionId, owner.profile)
  return route.open && route.gateway === activeGateway() ? row : undefined
}
