// @vitest-environment jsdom
import { waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

// A bare-profile owner (an untagged chat resumed on its own profile-only pooled backend) through the REAL gateway
// registry: its switch is watched on the socket its requests really use, not the window connection's scope.

const sockets = vi.hoisted(() => [] as Array<{ connectionState: string; request: ReturnType<typeof vi.fn> }>)
const owner = vi.hoisted(() => ({ holds: false }))

vi.mock('@/hermes', async original => ({
  ...(await original<Record<string, unknown>>()),
  HermesGateway: class {
    connectionState = 'closed'
    connect = vi.fn(async () => {
      this.connectionState = 'open'
    })
    request = vi.fn(async (method: string, params: Record<string, unknown>) => {
      if (this.connectionState !== 'open') {
        throw new Error('gateway is not connected')
      }

      return params?.key === 'persistent_reasoning' ? { value: owner.holds } : { method, params }
    })
    close = vi.fn()
    onEvent = vi.fn(() => () => {})
    onState = vi.fn(() => () => {})

    constructor() {
      sockets.push(this as never)
    }
  }
}))

const gateway = await import('./gateway')
const { closeSecondaryGateways, configureGatewayRegistry, openGatewayForProfile } = gateway
const { setPrimaryGateway, setPrimaryGatewayConnection } = gateway
const { noteGatewaySocketState } = await import('./gateway-socket-states')
const persistent = await import('./persistent-mode')
const { $persistentByChat, persistentChatForOwner, persistentChatKey, watchPersistent } = persistent
const { requestForSessionProfile } = await import('./session-request-router')

beforeEach(() => {
  sockets.length = 0
  owner.holds = false
  configureGatewayRegistry({ onEvent: vi.fn() })
  closeSecondaryGateways()
  ;(window as unknown as { hermesDesktop: unknown }).hermesDesktop = {
    getConnection: vi.fn(async (profile: null | string) =>
      profile ? { port: 5151, profile, token: 'secondary-token' } : { port: 4242, token: 'primary-token' }
    )
  }
})

afterEach(() => {
  closeSecondaryGateways()
  $persistentByChat.set({})
  delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
})

describe("a bare-profile owner's Persistent switch", () => {
  it('is forgotten when its own socket drops, re-read when it returns, and kept on an unrelated change', async () => {
    // A local primary with an explicit connection id, plus two profile-only pooled backends.
    const ambientRequest = vi.fn(async () => ({}))
    setPrimaryGateway({ connectionState: 'open', request: ambientRequest } as never, 'default')
    setPrimaryGatewayConnection({ connectionId: 'local', mode: 'local' } as never, 'default')
    await openGatewayForProfile('work')
    await openGatewayForProfile('play')
    const [work, play] = sockets

    const chat = persistentChatForOwner('work', { connectionId: 'local', profile: 'default' }, 'rt-bare')
    const request = (method: string, params?: Record<string, unknown>) =>
      requestForSessionProfile('work', ambientRequest as never, method, params)
    const value = () => $persistentByChat.get()[persistentChatKey(chat)]

    await watchPersistent(request, chat)
    noteGatewaySocketState()
    expect(value()).toBe(false)
    expect(work.request).toHaveBeenCalledWith('config.get', {
      key: 'persistent_reasoning',
      profile: 'work',
      session_id: 'rt-bare'
    })

    play.connectionState = 'closed' // another socket's state changes
    noteGatewaySocketState()
    expect(value()).toBe(false)

    work.connectionState = 'closed' // the chat's own socket drops
    noteGatewaySocketState()
    expect(value()).toBeUndefined()

    owner.holds = true // a restarted owner answers anew
    work.request.mockClear()
    work.connectionState = 'open'
    noteGatewaySocketState()
    await waitFor(() => expect(value()).toBe(true))
    expect(work.request).toHaveBeenCalledWith('config.get', expect.objectContaining({ profile: 'work' }))
    expect(ambientRequest).not.toHaveBeenCalled()
  })
})
