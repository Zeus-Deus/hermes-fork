import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { renderHook, waitFor } from '@testing-library/react'
import type { ReactNode } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { useModelControls } from '@/app/session/hooks/use-model-controls'
import { $confirmRequest, settleConfirm } from '@/store/confirm'
import { requestGatewayForAgent, requestGatewayForProfile } from '@/store/gateway'
import { $notifications } from '@/store/notifications'
import { $persistentByChat } from '@/store/persistent-mode'
import {
  $activeSessionId,
  $currentModel,
  $currentProvider,
  $selectedStoredSessionId,
  rotateFreshDraftKey,
  setSessionOwnerHint
} from '@/store/session'
import type * as SessionStates from '@/store/session-states'
import { $sessionStates } from '@/store/session-states'

import { rowPersistentControl } from './model-picker/persistent-row'
import { useModelMenuController } from './use-model-menu-controller'

// Persistent after a model pick, through the REAL pick path (useModelControls.selectModel: its confirmation
// dialog, its deferral and the pick ledger's verdict) and the real owner dispatch: the switch goes on only after
// an applied pick that is still the surface's newest, and always on the chat's own owner.

// The routed owner's socket (below the real session dispatcher): what its switch holds for the chat.
const owner = vi.hoisted(() => ({ holds: null as boolean | null }))

// A session's owner where the test names one (a bare profile is only learnt from a pooled socket's events).
const owners = vi.hoisted(() => new Map<string, string>())

const ownerSocket = (method: string, params?: Record<string, unknown>) => {
  if (params?.key !== 'persistent_reasoning') {
    return {}
  }

  if (method === 'config.set') {
    owner.holds = params.value === true
  }

  return { value: owner.holds }
}

vi.mock('@/store/gateway', async original => ({
  ...(await original<Record<string, unknown>>()),
  requestGatewayForAgent: vi.fn(
    async (_connection: string, _profile: string, method: string, params?: Record<string, unknown>) =>
      ownerSocket(method, params)
  ),
  requestGatewayForProfile: vi.fn(async (_profile: string, method: string, params?: Record<string, unknown>) =>
    ownerSocket(method, params)
  )
}))
vi.mock('@/store/session-states', async original => {
  const real = await original<typeof SessionStates>()

  return {
    ...real,
    knownOwnerForSession: (sessionId: null | string | undefined) =>
      (sessionId && owners.get(sessionId)) || real.knownOwnerForSession(sessionId)
  }
})
vi.mock('@/store/profile', async original => ({
  ...(await original<Record<string, unknown>>()),
  ensureGatewayAgent: vi.fn(async () => undefined),
  ensureGatewayProfile: vi.fn(async () => undefined)
}))

const ROUTE = { connectionId: 'remote', profile: 'desk', targetProfile: 'work' }

afterEach(() => {
  owner.holds = null
  owners.clear()
  vi.mocked(requestGatewayForProfile).mockClear()
  $activeSessionId.set(null)
  $persistentByChat.set({})
  $notifications.set([])
  $sessionStates.set({})
  vi.mocked(requestGatewayForAgent).mockClear()
})

type ModelReply = (n: number) => Promise<unknown> | unknown

function mount(modelReply: ModelReply, sessionId: null | string = 'rt-1', holds: boolean | null = null, path = '/') {
  $activeSessionId.set(sessionId)
  $currentModel.set('gpt-b')
  $currentProvider.set('relay')
  let persistent = holds // null: the chat's current model does not offer it
  let picks = 0
  const calls: string[] = []

  const requestGateway = vi.fn(async (method: string, params?: Record<string, unknown>) => {
    if (method === 'config.set' && params?.key === 'model') {
      picks += 1
      calls.push(`model ${String(params.value).split(' ')[0]}${params.confirm_expensive_model ? ' confirmed' : ''}`)

      return modelReply(picks)
    }

    if (params?.key === 'persistent_reasoning') {
      if (method === 'config.set') {
        calls.push(`persistent=${String(params.value)}`)
        persistent = params.value === true
      }

      return { key: 'persistent_reasoning', value: persistent }
    }

    return {
      providers: [
        { slug: 'relay', models: ['gpt-a', 'gpt-a-900k', 'gpt-a-fast', 'gpt-b'], persistent_models: ['gpt-a'] }
      ]
    }
  })

  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const wrapper = ({ children }: { children: ReactNode }) => (
    <MemoryRouter initialEntries={[path]}>
      <QueryClientProvider client={client}>{children}</QueryClientProvider>
    </MemoryRouter>
  )

  const { result } = renderHook(
    () => {
      const controls = useModelControls({ queryClient: client, requestGateway: requestGateway as never })

      return useModelMenuController({ onSelectModel: controls.selectModel, requestGateway: requestGateway as never })
    },
    { wrapper }
  )

  const failed = () => $notifications.get().some(n => n.kind === 'error')

  return { calls, failed, requestGateway, result }
}

const settle = () => new Promise(resolve => setTimeout(resolve, 50))

describe('the switch follows the pick it waited for', () => {
  it('turns the mode on after a guarded pick is confirmed in its dialog, with no notice while it is open', async () => {
    const guarded = { confirm_message: 'large context', confirm_required: true }
    const { calls, failed, result } = mount(n => (n === 1 ? guarded : {}))

    result.current.controller.selectWithPersistent?.('gpt-a', 'relay')
    await waitFor(() => expect($confirmRequest.get()).not.toBeNull())
    expect(calls).toEqual(['model gpt-a'])
    expect(failed()).toBe(false)

    settleConfirm(true)
    await waitFor(() => expect(calls).toEqual(['model gpt-a', 'model gpt-a confirmed', 'persistent=true']))
    expect(failed()).toBe(false)
  })

  it('ends off, quietly, when the dialog is declined', async () => {
    const { calls, failed, result } = mount(() => ({ confirm_message: 'large context', confirm_required: true }))

    result.current.controller.selectWithPersistent?.('gpt-a', 'relay')
    await waitFor(() => expect($confirmRequest.get()).not.toBeNull())
    settleConfirm(false)
    await settle()

    expect(calls).toEqual(['model gpt-a'])
    expect(failed()).toBe(false)
  })

  it('ends off with the notice when the pick is only queued for the next turn', async () => {
    const { calls, failed, result } = mount(() => ({ deferred: true }))

    result.current.controller.selectWithPersistent?.('gpt-a', 'relay')
    await settle()

    expect(calls).toEqual(['model gpt-a'])
    expect(failed()).toBe(true)
  })

  it('never turns the mode on for a pick a newer ordinary pick overtook', async () => {
    let releaseFirst!: (reply: unknown) => void
    const first = new Promise(resolve => (releaseFirst = resolve))
    const { calls, result } = mount(n => (n === 1 ? first : {}))

    result.current.controller.selectWithPersistent?.('gpt-a', 'relay')
    await waitFor(() => expect(calls).toEqual(['model gpt-a']))
    await result.current.controller.select('gpt-c', 'relay') // a newer, ordinary pick lands first
    releaseFirst({})
    await settle()

    expect(calls).toEqual(['model gpt-a', 'model gpt-c'])
  })
})

describe("the switch goes to the chat's own owner", () => {
  const persistentWrites = () =>
    vi
      .mocked(requestGatewayForAgent)
      .mock.calls.filter(([, , method, params]) => method === 'config.set' && params?.key === 'persistent_reasoning')

  it('on the current row and after a pick on another row, never through the window gateway', async () => {
    setSessionOwnerHint('rt-routed', ROUTE)
    const { calls, result } = mount(() => ({}), 'rt-routed')

    await waitFor(() => expect(result.current.controller.persistent).toBeUndefined())
    result.current.controller.selectWithPersistent?.('gpt-a', 'relay')
    await waitFor(() => expect(persistentWrites()).toHaveLength(1))

    expect(persistentWrites()[0]).toEqual([
      'remote',
      'desk',
      'config.set',
      { key: 'persistent_reasoning', profile: 'work', session_id: 'rt-routed', value: true }
    ])
    expect(calls).toEqual(['model gpt-a']) // the pick went out as before; the switch never took the ambient path
  })

  it("turns an offered current row on at the owner, through the session dispatcher, never the window's", async () => {
    setSessionOwnerHint('rt-own', ROUTE)
    owner.holds = false // the owner offers it on the chat's current model, off
    const { calls, requestGateway, result } = mount(() => ({}), 'rt-own')

    await waitFor(() => expect(result.current.controller.persistent).toEqual({ on: false, set: expect.any(Function) }))
    result.current.controller.persistent!.set(true)
    await waitFor(() => expect(result.current.controller.persistent?.on).toBe(true))

    expect(persistentWrites()).toEqual([
      [
        'remote',
        'desk',
        'config.set',
        { key: 'persistent_reasoning', profile: 'work', session_id: 'rt-own', value: true }
      ]
    ])
    expect(requestGateway.mock.calls.some(([, params]) => params?.key === 'persistent_reasoning')).toBe(false)
    expect(calls).toEqual([])
  })
})

describe('fix pass 5', () => {
  it("a bare-profile owner's switch is read and written on that profile's socket, naming that profile", async () => {
    owners.set('rt-bare', 'work') // an untagged chat resumed on its own pooled backend; the window stays on default
    owner.holds = false
    const { requestGateway, result } = mount(() => ({}), 'rt-bare')

    await waitFor(() => expect(result.current.controller.persistent).toEqual({ on: false, set: expect.any(Function) }))
    result.current.controller.persistent!.set(true)
    await waitFor(() => expect(result.current.controller.persistent?.on).toBe(true))

    const asked = vi
      .mocked(requestGatewayForProfile)
      .mock.calls.map(([profile, method, params]) => [profile, method, params])

    expect(asked).toContainEqual([
      'work',
      'config.get',
      { key: 'persistent_reasoning', profile: 'work', session_id: 'rt-bare' }
    ])
    expect(asked).toContainEqual([
      'work',
      'config.set',
      { key: 'persistent_reasoning', profile: 'work', session_id: 'rt-bare', value: true }
    ])
    expect(requestGateway.mock.calls.some(([, params]) => params?.key === 'persistent_reasoning')).toBe(false)
  })

  async function heldGuardedPick(confirm: boolean) {
    const guarded = { confirm_message: 'large context', confirm_required: true }
    const { calls, result } = mount(n => (n === 1 ? guarded : {}), 'rt-1', false) // A offers it, off

    await waitFor(() => expect(result.current.controller.persistent?.on).toBe(false))
    result.current.controller.selectWithPersistent?.('gpt-a', 'relay')
    await waitFor(() => expect($confirmRequest.get()).not.toBeNull())
    result.current.controller.persistent!.set(true) // a second click on B, now the optimistic current row
    await settle()
    expect(calls).toEqual(['model gpt-a'])

    settleConfirm(confirm)
    await settle()

    return { calls, result }
  }

  it('holds the switch while a guarded pick waits; declined, the mode stays off on the old model', async () => {
    const { calls, result } = await heldGuardedPick(false)

    expect(calls).toEqual(['model gpt-a'])
    expect($currentModel.get()).toBe('gpt-b')
    expect(result.current.controller.persistent?.on).toBe(false)
  })

  it('holds the switch while a guarded pick waits; confirmed, exactly one write, after B applied', async () => {
    const { calls } = await heldGuardedPick(true)

    expect(calls).toEqual(['model gpt-a', 'model gpt-a confirmed', 'persistent=true'])
  })

  it('arms an offered row on the draft through the real pick without creating a session or writing config', async () => {
    const { requestGateway, result } = mount(() => ({}), null)
    await waitFor(() => expect(result.current.modelOptions.data).toBeDefined())
    expect(result.current.controller.persistent).toBeUndefined() // gpt-b is not offered
    const row = { isCurrent: false, model: 'gpt-a', offered: true, provider: 'relay' }
    rowPersistentControl(row, result.current.controller)!.set(true)
    await waitFor(() => expect(result.current.controller.persistent?.on).toBe(true))
    expect($currentModel.get()).toBe('gpt-a')
    expect(requestGateway.mock.calls.every(([method]) => method === 'model.options')).toBe(true)
    rotateFreshDraftKey()
    await waitFor(() => expect(result.current.controller.persistent?.on).toBe(false))
  })

  it('does not arm a routed chat before its stored selection has caught up', async () => {
    const { result } = mount(() => ({}), null, null, '/reopening')
    await waitFor(() => expect(result.current.modelOptions.data).toBeDefined())
    expect(result.current.controller.selectWithPersistent).toBeUndefined()
  })

  it('does not infer Persistent for an unlisted fast sibling from its base model', async () => {
    const { result } = mount(() => ({}), null)
    $currentModel.set('gpt-a-fast')
    await waitFor(() => expect(result.current.modelOptions.data).toBeDefined())
    expect(result.current.controller.persistent).toBeUndefined()
  })

  it('keeps the extended variant, disarms on a model pick, and never arms a stored chat awaiting resume', async () => {
    const { result } = mount(() => ({}), null)
    $currentModel.set('gpt-a-900k')
    await waitFor(() => expect(result.current.controller.persistent?.on).toBe(false))
    result.current.controller.persistent!.set(true)
    await waitFor(() => expect(result.current.controller.persistent?.on).toBe(true))
    expect($currentModel.get()).toBe('gpt-a-900k')
    await result.current.controller.select('gpt-a', 'relay')
    await waitFor(() => expect(result.current.controller.persistent?.on).toBe(false))
    $selectedStoredSessionId.set('awaiting-resume')
    try {
      await waitFor(() => expect(result.current.controller.selectWithPersistent).toBeUndefined())
      expect(result.current.controller.persistent).toBeUndefined()
    } finally {
      $selectedStoredSessionId.set(null)
    }
  })

  it('holds the switch for a click before the guarded reply itself, and writes nothing when declined', async () => {
    let reply!: (answer: unknown) => void
    const held = new Promise(resolve => (reply = resolve))
    const { calls, result } = mount(n => (n === 1 ? held : {}), 'rt-1', false)

    await waitFor(() => expect(result.current.controller.persistent?.on).toBe(false))
    result.current.controller.selectWithPersistent?.('gpt-a', 'relay')
    await waitFor(() => expect(calls).toEqual(['model gpt-a']))
    result.current.controller.persistent!.set(true) // before the owner has even answered the pick
    reply({ confirm_message: 'large context', confirm_required: true })
    await waitFor(() => expect($confirmRequest.get()).not.toBeNull())
    settleConfirm(false)
    await settle()

    expect(calls).toEqual(['model gpt-a'])
    expect(result.current.controller.persistent?.on).toBe(false)
  })
})
