import { DEFAULT_REASONING_EFFORT, type ModelOptionsResult } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { useQuery } from '@tanstack/react-query'
import { atom } from 'nanostores'
import { useCallback, useEffect, useRef } from 'react'

import { useSessionView } from '@/app/chat/session-view'
import { useRouterLocation } from '@/app/contrib/frozen-location'
import { routeSessionId } from '@/app/routes'
import {
  bumpModelPickEpoch,
  currentModelPickEpoch,
  modelPickKey,
  readReconciledPickRoute
} from '@/app/session/hooks/model-pick-ledger'
import type { HermesGateway } from '@/hermes'
import { useI18n } from '@/i18n'
import { contextPickBase } from '@/lib/context-variant'
import { catalogProviderMatches, modelOptionsQueryKey, requestModelOptions } from '@/lib/model-options'
import { currentPickerSelection } from '@/lib/model-status-label'
import { $daybreakByProfile, daybreakKey, setDaybreak, syncDaybreak } from '@/store/daybreak'
import { $draftPersistent, armDraftPersistent, clearDraftPersistent, draftScope } from '@/store/draft-persistent'
import {
  $modelPresets,
  applyModelPreset,
  getModelPreset,
  type ModelPreset,
  modelPresetKey,
  modelPresetServiceTier,
  setModelPreset
} from '@/store/model-presets'
import { notify } from '@/store/notifications'
import {
  $persistentByChat,
  type PersistentChat,
  persistentChatForOwner,
  persistentChatKey,
  persistentPickPending,
  type PersistentRequester,
  pickThenPersistent,
  refreshPersistent,
  setPersistent,
  syncPersistent,
  watchPersistent
} from '@/store/persistent-mode'
import { $defaultReasoningEffort, markComposerSelectionManual } from '@/store/session'
import { requestForSessionProfile, sessionRpcNeedsProfileRoute } from '@/store/session-request-router'
import { knownOwnerForSession } from '@/store/session-states'

import type { ModelMenuController } from './model-catalog-menu'
import { modelPickerCopy } from './model-picker/copy'
import { offersPersistent } from './model-picker/persistent-row'

const UNKNOWN_SERVICE_TIER = atom('')
const optionEdits = new Map<string, symbol>()
const selectCallEpochs = new Map<number, number>()
let nextSelectCallId = 0

const nextEdit = (key: string) => {
  const revision = Symbol(key)
  optionEdits.set(key, revision)

  return revision
}

export interface ModelSelection {
  model: string
  provider: string
  /** Runtime id of the surface that opened the menu. When set, the switch
   *  targets that session (a tile) instead of the primary `$activeSessionId`. */
  sessionId?: null | string
  /** The pick's final word, once known (after a confirmation dialog, too): for a caller that continues only
   *  on an applied pick that is still this surface's newest (Persistent after a pick). */
  settled?: (outcome: ModelPickOutcome) => void
}

/** `deferred`: queued for the chat's next turn, not applied; `superseded`: a newer pick overtook it. */
export type ModelPickOutcome = 'applied' | 'deferred' | 'refused' | 'superseded'

export interface ModelMenuHostProps {
  gateway?: HermesGateway
  ownerConnectionId?: string
  onSelectModel: (selection: ModelSelection) => Promise<boolean> | void
  profile?: string
  requestGateway: <T>(method: string, params?: Record<string, unknown>) => Promise<T>
  /** The registry profile whose socket carries this surface's requests, when it differs from `profile`
   *  (a tile remapped to another backend profile): only for watching that socket (store/persistent-mode). */
  socketProfile?: string
}

/**
 * The controller that gives a model-menu edit its meaning on a chat surface —
 * write through to THIS surface's session, remember the pick as a global
 * preset, keep the optimistic stores honest, and roll back on a failed gateway
 * write. Shared by the composer's model menu and its reasoning menu so both
 * pills edit the same session through one code path.
 */
export function useModelMenuController({
  gateway,
  onSelectModel,
  ownerConnectionId,
  profile = 'default',
  requestGateway,
  socketProfile
}: ModelMenuHostProps) {
  const { locale, t } = useI18n()
  // Bind to THIS surface's SessionView (primary or tile) so each pane's menu
  // shows/switches its own model — not the primary-only globals.
  const view = useSessionView()
  const activeSessionId = useStore(view.$runtimeId)
  const storedSessionId = useStore(view.$storedId)
  const currentFastMode = useStore(view.$fast)
  const currentServiceTier = useStore(view.$serviceTier ?? UNKNOWN_SERVICE_TIER)
  const currentModel = useStore(view.$model)
  const currentProvider = useStore(view.$provider)
  const currentReasoningEffort = useStore(view.$reasoningEffort)
  const currentReasoningEffortWire = useStore(view.$reasoningEffortWire)
  const currentReasoningEffortPending = useStore(view.$reasoningEffortPending)
  const modelPresets = useStore($modelPresets)
  const defaultEffort = useStore($defaultReasoningEffort) || DEFAULT_REASONING_EFFORT
  const touchesPrimary = view.kind === 'primary'

  // Subscribe to the SAME query the menu runs (identical key ⇒ React Query
  // dedupes, no second fetch). It must be a live subscription, not a cache
  // peek: with no model in the session store yet, currentPickerSelection falls
  // back to the catalog's reported current, and a non-reactive read would
  // never repaint that fallback once the catalog resolved.
  const modelOptions = useQuery({
    queryKey: modelOptionsQueryKey(profile, activeSessionId, ownerConnectionId),
    queryFn: (catalog): Promise<ModelOptionsResult> =>
      requestModelOptions({ catalog, gateway, profile, request: requestGateway, sessionId: activeSessionId })
  })

  const { model: optionsModel, provider: optionsProvider } = currentPickerSelection(
    { model: currentModel, provider: currentProvider },
    modelOptions.data
  )

  const hostScope = `${ownerConnectionId ?? ''}::${profile}`
  const latestHostScope = useRef(hostScope)
  latestHostScope.current = hostScope

  // Daybreak is read only once this account's catalog lists a model for it (`capabilities.daybreak`).
  const daybreakListed = (modelOptions.data?.providers ?? []).some(row =>
    Object.values(row.capabilities ?? {}).some(caps => caps?.daybreak)
  )

  const daybreakOn = useStore($daybreakByProfile)[daybreakKey(profile, ownerConnectionId)] ?? false

  // The primary menu's shared requester follows focus when called, and a queued write (store/daybreak.ts)
  // can go out after focus moved: bind reads and writes to THIS connection's gateway when the host has one.
  // A tile's requester is already bound to its owner route.
  const daybreakRequester = useCallback(
    (requester: typeof requestGateway) =>
      gateway
        ? (method: string, params?: Record<string, unknown>) => gateway.request(method, params)
        : (method: string, params?: Record<string, unknown>) => requester(method, params),
    [gateway]
  )

  const daybreakRequest = useRef(daybreakRequester(requestGateway))
  daybreakRequest.current = daybreakRequester(requestGateway)

  useEffect(() => {
    if (daybreakListed) {
      void syncDaybreak((method, params) => daybreakRequest.current(method, params), profile, ownerConnectionId).catch(
        () => undefined
      )
    }
  }, [daybreakListed, ownerConnectionId, profile])

  // The active chat's Persistent switch lives with the chat's own owner: a routed chat (another connection or
  // backend profile) is addressed as a typed `/reasoning persistent` addresses it, never through the window's
  // gateway. The requester is bound here, so a watch keeps the one it started with (the store outlives renders).
  const persistentRoute = ((): null | { chat: PersistentChat; request: PersistentRequester } => {
    if (!activeSessionId) {
      return null
    }

    const owner = knownOwnerForSession(activeSessionId)

    return sessionRpcNeedsProfileRoute(owner)
      ? {
          chat: persistentChatForOwner(owner, { connectionId: ownerConnectionId ?? '', profile }, activeSessionId),
          request: (method, params) => requestForSessionProfile(owner, requestGateway, method, params)
        }
      : {
          chat: { connectionId: ownerConnectionId ?? '', profile, sessionId: activeSessionId, socketProfile },
          request: daybreakRequester(requestGateway)
        }
  })()

  // Asked each time a menu opens (this hook mounts with it) and kept fresh by the store (turn ends, accepted
  // picks, reconnects).
  const persistentChat = persistentRoute?.chat ?? null
  const persistentKey = persistentChat ? persistentChatKey(persistentChat) : ''
  const draft = useStore($draftPersistent)
  // A URL naming an existing chat can precede both selection and runtime during a resume.
  const routed = routeSessionId(useRouterLocation()?.location.pathname ?? '/')
  const scope = touchesPrimary && !activeSessionId && !storedSessionId && !routed ? draftScope() : null
  const providerRow = scope && modelOptions.data?.providers?.find(row => catalogProviderMatches(row, optionsProvider))
  // Only the context suffix is stripped on the wire. A fast sibling is a distinct model.
  const offered = providerRow && offersPersistent(providerRow, contextPickBase(optionsModel) ?? optionsModel)
  const liveOn = useStore($persistentByChat)[persistentKey]
  const persistentOn = scope && (offered || draft?.scope === scope) ? draft?.scope === scope : liveOn

  useEffect(() => {
    if (persistentRoute) {
      void watchPersistent(persistentRoute.request, persistentRoute.chat)
    }
    // The chat's identity decides when to ask; the object is rebuilt every render.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [persistentKey, socketProfile])

  const setPersistentOn = (on: boolean) => {
    if (scope) {
      if (on) {
        armDraftPersistent(scope, optionsModel)
      } else if (draft === $draftPersistent.get()) {
        clearDraftPersistent()
      }

      return
    }

    // Held while a pick-then-Persistent waits for its pick: the chat still runs its old model.
    if (!persistentRoute || persistentPickPending(persistentRoute.chat)) {
      return
    }

    void setPersistent(persistentRoute.request, persistentRoute.chat, on).then(ok => {
      if (!ok) {
        notify({ id: 'persistent-update-failed', kind: 'error', message: modelPickerCopy(locale).persistentFailed })
      }
    })
  }

  const persistentFailed = () =>
    notify({ id: 'persistent-update-failed', kind: 'error', message: modelPickerCopy(locale).persistentFailed })

  // Another model's row: the chat's ordinary pick (no remembered effort: an ordinary level written after the
  // switch-on would turn it off again), then the switch, only once that pick is applied and still the newest
  // (its final word, a confirmation dialog included). A deferred pick, a busy chat or an owner that does not
  // offer it ends off with the notice; a refused or overtaken pick ends off quietly.
  const selectWithPersistent = (model: string, provider: string) => {
    if (scope && scope === draftScope() && !view.$runtimeId.get() && !view.$storedId.get()) {
      // A draft pick settles synchronously after painting the sticky selection. No gap before Send.
      void controller.select(model, provider, undefined, outcome => {
        if (outcome === 'applied') {
          armDraftPersistent(scope, model)
        }
      })

      return
    }

    if (!persistentRoute) {
      return
    }

    // The pick's final word; a pick that rejects ends as refused instead of leaving this pending.
    const pick = () =>
      new Promise<ModelPickOutcome>(resolve => {
        void Promise.resolve(controller.select(model, provider, undefined, resolve)).catch(() => resolve('refused'))
      })

    void pickThenPersistent(persistentRoute.request, persistentRoute.chat, pick).then(outcome => {
      if (outcome === 'busy' || outcome === 'deferred' || outcome === 'unavailable') {
        persistentFailed()
      }
    })
  }

  const endPersistentAfterPick = async (route: { chat: PersistentChat; request: PersistentRequester }) => {
    const { chat, request } = route
    await syncPersistent(request, chat)

    if ($persistentByChat.get()[persistentChatKey(chat)] === true) {
      await setPersistent(request, chat, false)
    }
  }

  const pickLedgerKey = modelPickKey(activeSessionId || 'draft', ownerConnectionId, profile)

  const matchesSurface = (route: { model: string; provider: string }) =>
    latestHostScope.current === hostScope &&
    view.$runtimeId.get() === activeSessionId &&
    (!view.$model.get() || view.$model.get().replace(/-fast$/, '') === route.model.replace(/-fast$/, '')) &&
    (!view.$provider.get() || view.$provider.get() === route.provider)

  const resolvedSurfaceRoute = (row: { model: string; provider: string }) =>
    activeSessionId
      ? (readReconciledPickRoute(modelPickKey(activeSessionId, ownerConnectionId, profile), row) ?? row)
      : row

  const patchPreset = (
    patch: ModelPreset,
    row: { model: string; provider: string },
    failMessage: string,
    guard?: { pickEpoch?: number; surfaceRoute: { model: string; provider: string } },
    afterEffort?: (applied: boolean) => void
  ) => {
    let effortNotApplied = false
    const surfaceRoute = guard?.surfaceRoute ?? resolvedSurfaceRoute(row)
    const pickEpoch = guard?.pickEpoch

    const dimensions = [
      ...(patch.effort !== undefined ? ['effort' as const] : []),
      ...(modelPresetServiceTier(patch) !== undefined ? ['speed' as const] : [])
    ]

    const stamps = new Map(
      dimensions.map(dimension => {
        const ownerKey = `${hostScope}::${activeSessionId ?? 'draft'}::${dimension}`
        const presetKey = `${modelPresetKey(row.provider, row.model)}::${dimension}`

        return [dimension, { ownerKey, presetKey, owner: nextEdit(ownerKey), preset: nextEdit(presetKey) }]
      })
    )

    setModelPreset(row.provider, row.model, patch)

    if (touchesPrimary) {
      markComposerSelectionManual()
    }

    void applyModelPreset(patch, {
      failMessage,
      scope: hostScope,
      primary: touchesPrimary,
      // A level picked while a reply streams is the owner's for the next turn, like a model pick.
      request: async <T>(method: string, params?: Record<string, unknown>) => {
        const result = await requestGateway<T>(method, params)

        if ((result as { status?: unknown } | undefined)?.status === 'deferred') {
          notify({
            id: `model-pick-deferred-${activeSessionId}`,
            kind: 'info',
            message: t.shell.modelMenu.pickDeferred(String(params?.value ?? ''))
          })
        }

        return result
      },
      sessionId: activeSessionId,
      isCurrent: dimension => {
        const stamp = stamps.get(dimension)!

        const current =
          optionEdits.get(stamp.ownerKey) === stamp.owner &&
          (pickEpoch === undefined || currentModelPickEpoch(pickLedgerKey) === pickEpoch) &&
          matchesSurface(surfaceRoute)

        // A superseded effort write is not sent: its follow-up (the Persistent off) is not either.
        effortNotApplied = effortNotApplied || (dimension === 'effort' && !current)

        return current
      },
      onFailure: (dimension, confirmed) => {
        effortNotApplied = effortNotApplied || dimension === 'effort'
        const stamp = stamps.get(dimension)!

        if (optionEdits.get(stamp.presetKey) !== stamp.preset) {
          return
        }

        const current = getModelPreset(row.provider, row.model)

        if (dimension === 'effort' && current.effort === patch.effort) {
          setModelPreset(row.provider, row.model, { effort: confirmed.effort })
        } else if (dimension === 'speed' && modelPresetServiceTier(current) === modelPresetServiceTier(patch)) {
          setModelPreset(row.provider, row.model, {
            fast: confirmed.fast ?? false,
            serviceTier: modelPresetServiceTier(confirmed) ?? 'normal'
          })
        }
      }
    }).finally(() => {
      afterEffort?.(!effortNotApplied)
      // A settled request only releases its own stamps; a newer writer keeps
      // its identity, even when another session edits the same model preset.
      for (const stamp of stamps.values()) {
        if (optionEdits.get(stamp.ownerKey) === stamp.owner) {
          optionEdits.delete(stamp.ownerKey)
        }

        if (optionEdits.get(stamp.presetKey) === stamp.preset) {
          optionEdits.delete(stamp.presetKey)
        }
      }
    })
  }

  const controller: ModelMenuController = {
    // Selecting a model row restores that model's remembered preset onto the
    // session (effort/fast). applyModelPreset owns the batched gateway write.
    applyPreset: (preset, row, pickToken) => {
      let pickEpoch: number | undefined

      if (pickToken !== undefined) {
        pickEpoch = selectCallEpochs.get(pickToken)
        selectCallEpochs.delete(pickToken)

        if (pickEpoch === undefined || currentModelPickEpoch(pickLedgerKey) !== pickEpoch) {
          return
        }
      }

      const surfaceRoute = resolvedSurfaceRoute(row)

      if (!matchesSurface(surfaceRoute)) {
        return
      }

      patchPreset(preset, row, t.shell.modelOptions.updateFailed, { pickEpoch, surfaceRoute })
    },

    beginSelect: () => ++nextSelectCallId,

    current: {
      effort: currentReasoningEffort,
      effortPending: currentReasoningEffortPending,
      effortWire: currentReasoningEffortWire,
      fast: currentFastMode,
      serviceTier: currentServiceTier,
      model: optionsModel,
      provider: optionsProvider
    },

    presetFor: (provider, model) => modelPresets[modelPresetKey(provider, model)] ?? {},

    // The catalog owns draft availability; a live session answers for itself.
    persistent: typeof persistentOn === 'boolean' ? { on: persistentOn, set: setPersistentOn } : undefined,
    selectWithPersistent: persistentChat || scope ? selectWithPersistent : undefined,

    daybreak: {
      on: daybreakOn,
      set: on => {
        void setDaybreak(daybreakRequester(requestGateway), profile, on, ownerConnectionId).then(ok => {
          if (!ok) {
            notify({ id: 'daybreak-update-failed', kind: 'error', message: t.shell.modelOptions.daybreakFailed })
          }
        })
      }
    },

    // The composer picker never persists the profile default. With a session it
    // scopes the switch to that session; with none it's UI state shipped on the
    // next session.create. Always stamp sessionId from this surface so a tile
    // switch never hits the primary (busy) session by accident.
    select: (model, provider, pickToken, settled) => {
      if (scope && draft?.scope === scope && draft === $draftPersistent.get()) {
        clearDraftPersistent()
      }
      const beforeEpoch = currentModelPickEpoch(pickLedgerKey)
      const pending = onSelectModel({ model, provider, sessionId: activeSessionId || null, settled })
      const afterEpoch = currentModelPickEpoch(pickLedgerKey)
      const epoch = afterEpoch !== beforeEpoch ? afterEpoch : bumpModelPickEpoch(pickLedgerKey)

      if (pickToken !== undefined) {
        selectCallEpochs.set(pickToken, epoch)
      }

      if (!pending || typeof pending.then !== 'function') {
        return pending
      }

      return pending.then(
        applied => {
          if (applied === false && pickToken !== undefined) {
            selectCallEpochs.delete(pickToken)
          }

          if (activeSessionId) {
            refreshPersistent(activeSessionId) // an accepted pick turned the owner's switch off
          }

          return applied
        },
        err => {
          if (pickToken !== undefined) {
            selectCallEpochs.delete(pickToken)
          }

          throw err
        }
      )
    },

    setOptions: (patch, row) => {
      // Editing always records the model's global preset (keyed by
      // provider::model, not per-surface — a tile edit re-applies to that model
      // everywhere); the active model also gets it pushed onto its OWN session.
      // Non-active edits stay preset-only — no model switch, no session write.
      if (!row.isActive) {
        setModelPreset(row.provider, row.model, patch)

        // Invalidate a pending rollback for the same globally remembered dimension.
        if (patch.effort !== undefined) {
          nextEdit(`${modelPresetKey(row.provider, row.model)}::effort`)
        }

        if (modelPresetServiceTier(patch) !== undefined) {
          nextEdit(`${modelPresetKey(row.provider, row.model)}::speed`)
        }

        return
      }

      // An applied ordinary level ends Persistent at the owner. Ask it afterwards; only a pick that left the
      // switch on (the same level again) sends the off. A refused pick leaves Persistent as it was.
      const route = persistentOn === true && patch.effort !== undefined ? persistentRoute : null

      patchPreset(patch, row, t.shell.modelOptions.updateFailed, undefined, applied => {
        if (applied && scope && patch.effort !== undefined && draft === $draftPersistent.get()) {
          clearDraftPersistent()
        }
        if (applied && route) {
          void endPersistentAfterPick(route)
        }
      })
    }
  }

  return { activeSessionId, controller, defaultEffort, modelOptions }
}
