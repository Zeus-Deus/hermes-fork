import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { renderHook, waitFor } from '@testing-library/react'
import type { ReactNode } from 'react'
import { describe, expect, it, vi } from 'vitest'

import type { HermesGateway } from '@/hermes'
import { $daybreakByProfile, daybreakKey } from '@/store/daybreak'
import { $notifications } from '@/store/notifications'
import { $persistentByChat, persistentPickPending } from '@/store/persistent-mode'
import { $activeSessionId, $currentModel, $currentProvider } from '@/store/session'
import { $sessionStates } from '@/store/session-states'

import { type ModelSelection, useModelMenuController } from './use-model-menu-controller'

it('a level picked while a reply streams applies from the next message instead of failing (MP-24)', async () => {
  $activeSessionId.set('runtime-1')
  $currentModel.set('gemini-3.1-pro')
  $currentProvider.set('google')
  $notifications.set([])

  const requestGateway = vi.fn(async (method: string) =>
    method === 'config.set'
      ? { ok: true, operation: 'reasoning', status: 'deferred', value: 'high' }
      : { providers: [] }
  )

  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })

  const wrapper = ({ children }: { children: ReactNode }) => (
    <QueryClientProvider client={client}>{children}</QueryClientProvider>
  )

  const { result } = renderHook(
    () => useModelMenuController({ onSelectModel: vi.fn(), requestGateway: requestGateway as never }),
    { wrapper }
  )

  result.current.controller.setOptions(
    { effort: 'high' },
    { isActive: true, model: 'gemini-3.1-pro', provider: 'google' }
  )

  await waitFor(() =>
    expect($notifications.get()).toContainEqual(
      expect.objectContaining({ kind: 'info', message: 'high applies from your next message' })
    )
  )
  expect($notifications.get().some(n => n.kind === 'error')).toBe(false)
})

it('a queued Daybreak flip goes to the connection that was clicked, not the one focused later', async () => {
  $daybreakByProfile.set({})

  let releaseFirst!: (value: unknown) => void

  const firstReply = new Promise(resolve => {
    releaseFirst = resolve
  })

  const local = {
    request: vi.fn((method: string, params?: Record<string, unknown>) =>
      method === 'config.set' && params?.value === true ? firstReply : Promise.resolve({ value: params?.value })
    )
  }

  const remote = {
    request: vi.fn(async (_method: string, params?: Record<string, unknown>) => ({ value: params?.value }))
  }

  // The primary menu's shared requester follows focus: it reaches whichever connection is focused when called.
  const focusedRequest = vi.fn(async () => ({ providers: [] }))
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })

  const wrapper = ({ children }: { children: ReactNode }) => (
    <QueryClientProvider client={client}>{children}</QueryClientProvider>
  )

  const { rerender, result } = renderHook(
    ({ gateway, connection }: { connection: string; gateway: typeof local }) =>
      useModelMenuController({
        gateway: gateway as unknown as HermesGateway,
        onSelectModel: vi.fn(),
        ownerConnectionId: connection,
        profile: 'default',
        requestGateway: focusedRequest as never
      }),
    { initialProps: { connection: 'local', gateway: local }, wrapper }
  )

  result.current.controller.daybreak?.set(true)
  result.current.controller.daybreak?.set(false) // queued behind the first write
  rerender({ connection: 'remote', gateway: remote }) // focus moves to another connection's `default`

  releaseFirst({ value: true })
  // The same gateway also answers the active chat's Persistent read; only the Daybreak writes count here.
  const daybreakCalls = () => local.request.mock.calls.filter(([, params]) => params?.key === 'daybreak')
  await waitFor(() => expect(daybreakCalls()).toHaveLength(2))

  expect(daybreakCalls().at(-1)).toEqual(['config.set', { key: 'daybreak', profile: 'default', value: false }])
  expect(remote.request).not.toHaveBeenCalledWith('config.set', expect.anything())
  expect(focusedRequest).not.toHaveBeenCalledWith('config.set', expect.anything())
  await waitFor(() => expect($daybreakByProfile.get()[daybreakKey('default', 'local')]).toBe(false))
})

describe('an ordinary effort pick while Persistent is on', () => {
  async function pick(rejectEffort: boolean, ownerClearsOnPick: boolean) {
    $activeSessionId.set('runtime-p')
    $currentModel.set('gpt-a')
    $currentProvider.set('relay')
    $persistentByChat.set({})
    let persistent = true
    const calls: string[] = []

    const requestGateway = vi.fn(async (method: string, params?: Record<string, unknown>) => {
      if (method === 'config.set' && params?.key === 'reasoning') {
        calls.push('effort')

        if (rejectEffort) {
          throw new Error('revision_conflict')
        }

        persistent = persistent && !ownerClearsOnPick // the same level again leaves the switch on

        return { key: 'reasoning', value: params.value }
      }

      if (params?.key === 'persistent_reasoning') {
        if (method === 'config.set') {
          calls.push(`persistent=${String(params.value)}`)
          persistent = params.value === true
        }

        return { key: 'persistent_reasoning', value: persistent }
      }

      return { providers: [] }
    })

    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })

    const wrapper = ({ children }: { children: ReactNode }) => (
      <QueryClientProvider client={client}>{children}</QueryClientProvider>
    )

    const { result } = renderHook(
      () => useModelMenuController({ onSelectModel: vi.fn(), requestGateway: requestGateway as never }),
      { wrapper }
    )

    await waitFor(() => expect(result.current.controller.persistent?.on).toBe(true))
    result.current.controller.setOptions({ effort: 'high' }, { isActive: true, model: 'gpt-a', provider: 'relay' })
    await waitFor(() => expect(calls[0]).toBe('effort'))
    await new Promise(resolve => setTimeout(resolve, 50))

    return { calls, persistent }
  }

  it('sends the pick first, and the off only when the owner left the switch on', async () => {
    const same = await pick(false, false)

    expect(same.calls).toEqual(['effort', 'persistent=false'])
    expect(same.persistent).toBe(false)

    const cleared = await pick(false, true)

    expect(cleared.calls).toEqual(['effort'])
  })

  it('leaves Persistent on when the pick is refused', async () => {
    const refused = await pick(true, false)

    expect(refused.calls).toEqual(['effort'])
    expect(refused.persistent).toBe(true)
  })
})

describe("turning Persistent on from another model's row", () => {
  async function turnOn({ applied = true, busy = false, offered = true, rejects = false } = {}) {
    $activeSessionId.set('runtime-q')
    $currentModel.set('gpt-b')
    $currentProvider.set('relay')
    $persistentByChat.set({})
    $notifications.set([])
    $sessionStates.set(busy ? { 'runtime-q': { busy: true } as never } : {})
    let persistent: boolean | null = null // the chat's current model does not offer it
    const calls: string[] = []

    // A stand-in pick reporting its final word; the real pick path is in persistent-pick-paths.test.tsx.
    const onSelectModel = vi.fn(async ({ model, settled }: ModelSelection) => {
      calls.push(`pick ${model}`)

      if (rejects) {
        throw new Error('pick failed') // a pick that rejects without its final word
      }

      settled?.(applied ? 'applied' : 'refused')

      return applied
    })

    const requestGateway = vi.fn(async (method: string, params?: Record<string, unknown>) => {
      if (params?.key === 'persistent_reasoning') {
        if (method === 'config.set') {
          calls.push(`persistent=${String(params.value)}`)

          if (!offered) {
            throw new Error('persistent_unavailable')
          }

          persistent = params.value === true
        }

        return { key: 'persistent_reasoning', value: offered ? persistent : null }
      }

      return { providers: [] }
    })

    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })

    const wrapper = ({ children }: { children: ReactNode }) => (
      <QueryClientProvider client={client}>{children}</QueryClientProvider>
    )

    const { result } = renderHook(
      () => useModelMenuController({ onSelectModel: onSelectModel as never, requestGateway: requestGateway as never }),
      { wrapper }
    )

    await waitFor(() => expect(requestGateway).toHaveBeenCalledWith('config.get', expect.anything()))
    result.current.controller.selectWithPersistent?.('gpt-a', 'relay')
    await new Promise(resolve => setTimeout(resolve, 50))
    $sessionStates.set({})

    return {
      calls,
      failed: $notifications.get().some(n => n.kind === 'error'),
      held: persistentPickPending({ connectionId: '', profile: 'default', sessionId: 'runtime-q' }),
      on: result.current.controller.persistent?.on
    }
  }

  it('picks the model first and turns the mode on only after the owner accepted it', async () => {
    const accepted = await turnOn()

    expect(accepted.calls).toEqual(['pick gpt-a', 'persistent=true'])
    expect(accepted.on).toBe(true)
    expect(accepted.failed).toBe(false)
  })

  it('ends off with nothing pending when the pick is refused or the owner does not offer it', async () => {
    const refused = await turnOn({ applied: false })

    expect(refused.calls).toEqual(['pick gpt-a'])
    expect(refused.on).toBeUndefined()

    const unavailable = await turnOn({ offered: false })

    expect(unavailable.calls).toEqual(['pick gpt-a', 'persistent=true'])
    expect(unavailable.on).toBeUndefined() // the owner's null: no switch, nothing optimistic left behind
    expect(unavailable.failed).toBe(true)
  })

  it('sends nothing for a busy chat, whose pick would only wait for the next turn', async () => {
    const busy = await turnOn({ busy: true })

    expect(busy.calls).toEqual([])
    expect(busy.failed).toBe(true)
  })

  it('ends a pick that rejects as refused: nothing more is sent and the switch is not left held', async () => {
    const rejected = await turnOn({ rejects: true })

    expect(rejected.calls).toEqual(['pick gpt-a'])
    expect(rejected.held).toBe(false)
    expect(rejected.failed).toBe(false)
  })
})
