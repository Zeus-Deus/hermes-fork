import { atom } from 'nanostores'

import { $freshDraftKey } from './composer'
import {
  $activeGatewayProfile,
  $newChatConnectionId,
  $newChatProfile,
  $newChatRoute,
  resolveNewChatOwnerRoute,
  subscribeNewChatIntent
} from './profile'
import { $activeSessionId, $currentModel, $currentProvider, $selectedStoredSessionId } from './session'

// One primary draft per window. Nothing persisted, no runtime, socket or pending send owned by the menu.
export function draftScope() {
  const route = resolveNewChatOwnerRoute()

  return JSON.stringify([
    $freshDraftKey.get(),
    route?.connectionId,
    route?.profile ?? $newChatProfile.get() ?? $activeGatewayProfile.get(),
    route?.targetProfile
  ])
}

export const $draftPersistent = atom<null | { scope: string; model: string }>(null)
let release: (() => void)[] = []

export function clearDraftPersistent() {
  for (const stop of release.splice(0)) {
    stop()
  }
  $draftPersistent.set(null)
}

export function armDraftPersistent(scope: string, model: string) {
  if ($activeSessionId.get() || $selectedStoredSessionId.get() || scope !== draftScope()) {
    return
  }

  clearDraftPersistent()
  // Invalidate even on an A → B → A switch. A send holds this exact object until its create settles.
  const changedOwner = () => {
    if (draftScope() !== scope) {
      clearDraftPersistent()
    }
  }
  release = [
    subscribeNewChatIntent(clearDraftPersistent),
    $freshDraftKey.listen(clearDraftPersistent),
    $selectedStoredSessionId.listen(clearDraftPersistent),
    $activeSessionId.listen(clearDraftPersistent),
    $currentModel.listen(clearDraftPersistent),
    $currentProvider.listen(clearDraftPersistent),
    $newChatRoute.listen(changedOwner),
    $newChatProfile.listen(changedOwner),
    $newChatConnectionId.listen(changedOwner),
    $activeGatewayProfile.listen(changedOwner)
  ]
  $draftPersistent.set({ scope, model })
}
