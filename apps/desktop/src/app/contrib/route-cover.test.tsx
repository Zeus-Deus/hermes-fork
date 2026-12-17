import { act, cleanup, render, screen } from '@testing-library/react'
import { useLayoutEffect } from 'react'
import { MemoryRouter, Route, useNavigate } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, onTestFinished, vi } from 'vitest'

import { usePortalZoneHeader } from '@/app/redesign/portal-conversation-header'
import { usePaneVisible } from '@/components/pane-shell/pane-visibility'
import { group } from '@/components/pane-shell/tree/model'
import { registry } from '@/contrib/registry'
import { $shellChoice } from '@/store/shell-variant'

import { KeptChatRoutes, LayoutTreeCover } from './route-cover'

afterEach(() => {
  cleanup()
  vi.useRealTimers()
  vi.restoreAllMocks()
})

let go: (to: string) => void = () => undefined

function Navigator() {
  go = useNavigate()

  return null
}

// The redesign's nesting: a route overlay covers the whole layout tree, and inside it the kept chat
// is covered by any workspace page.
function Shell() {
  return (
    <MemoryRouter initialEntries={['/s1']}>
      <Navigator />
      <LayoutTreeCover>
        <KeptChatRoutes
          chat={<Route element={<textarea aria-label="Composer" />} path="/:sessionId" />}
          pages={<Route element={<p>Library</p>} path="/artifacts" />}
        />
      </LayoutTreeCover>
    </MemoryRouter>
  )
}

const composer = () => screen.getByLabelText('Composer')

it('keeps zone headers quiet between chats but hides their controls behind an overlay', () => {
  const previous = $shellChoice.get()
  const dispose = registry.register({
    area: 'panes',
    id: 'workspace',
    title: 'My chat',
    data: { placement: 'main' },
    render: () => null
  })
  onTestFinished(() => {
    dispose()
    $shellChoice.set(previous)
  })
  $shellChoice.set(true)
  const node = group(['workspace'], { id: 'main' })
  let paints = 0

  function Zone() {
    const chrome = usePortalZoneHeader(node, {
      active: 'workspace',
      isCollapsePane: () => false,
      paneFor: id => registry.getArea('panes').find(c => c.id === id),
      shown: node.panes
    })
    paints += 1

    return chrome.conversationHeader
  }

  const { container } = render(
    <MemoryRouter initialEntries={['/first']}>
      <Navigator />
      <LayoutTreeCover>
        <Zone />
      </LayoutTreeCover>
    </MemoryRouter>
  )
  const controls = () => container.querySelector('[data-slot="portal-chat-bar-tools"]')
  expect(controls()).not.toBeNull()
  paints = 0
  act(() => go('/second'))
  expect(paints).toBe(0)
  act(() => go('/settings'))
  expect(controls()).toBeNull()
  act(() => go('/second'))
  expect(controls()).not.toBeNull()
})

/** Opening a cover makes the chat inert, which blurs it in a browser (jsdom only marks it). */
function leaveChatFor(to: string) {
  act(() => go(to))
  act(() => composer().blur())
}

it('keeps the chat mounted, inert and hidden under an overlay and under a page', () => {
  render(<Shell />)
  const kept = composer()

  leaveChatFor('/settings')
  expect(kept.closest('[inert]')).not.toBeNull()

  act(() => go('/artifacts'))
  expect(screen.getByText('Library')).toBeTruthy()
  expect(composer()).toBe(kept)
  expect(kept.closest('[aria-hidden="true"]')).not.toBeNull()
  expect(kept.closest('[inert]')).not.toBeNull()
})

it('gives focus back to the chat only once the chat itself is uncovered', () => {
  render(<Shell />)
  act(() => composer().focus())

  leaveChatFor('/settings')
  // The overlay gives way to a page: the layout tree uncovers but the chat stays covered, so the
  // focus the tree remembers (the composer) must not be handed back into the still-inert chat.
  act(() => go('/artifacts'))
  expect(document.activeElement).toBe(document.body)

  act(() => go('/s1'))
  expect(document.activeElement).toBe(composer())
})

it('gives focus back to the chat when an overlay closes straight onto it', () => {
  render(<Shell />)
  act(() => composer().focus())

  leaveChatFor('/settings')
  act(() => go('/s1'))
  expect(document.activeElement).toBe(composer())
})

it('flips usePaneVisible to false while covered by an overlay or workspace page', () => {
  function VisibilityProbe({ label }: { label: string }) {
    const visible = usePaneVisible()

    return <span data-visible={String(visible)}>{label}</span>
  }

  render(
    <MemoryRouter initialEntries={['/s1']}>
      <Navigator />
      <LayoutTreeCover>
        <KeptChatRoutes
          chat={<Route element={<VisibilityProbe label="chat" />} path="/:sessionId" />}
          pages={<Route element={<VisibilityProbe label="library" />} path="/artifacts" />}
        />
      </LayoutTreeCover>
    </MemoryRouter>
  )

  expect(screen.getByText('chat').dataset.visible).toBe('true')

  act(() => go('/settings'))
  expect(screen.getByText('chat').dataset.visible).toBe('false')

  act(() => go('/artifacts'))
  expect(screen.getByText('chat').dataset.visible).toBe('false')
  expect(screen.getByText('library').dataset.visible).toBe('true')

  act(() => go('/s1'))
  expect(screen.getByText('chat').dataset.visible).toBe('true')
})

/** The chat with a draft in a rich box, on `/s1`. `onShow` runs as app code does when the chat is back. */
function renderDraft(onShow: () => void = () => undefined) {
  function Draft() {
    const visible = usePaneVisible()

    useLayoutEffect(() => {
      if (visible) {
        onShow()
      }
    }, [visible])

    return (
      <div aria-label="Composer" contentEditable suppressContentEditableWarning tabIndex={0}>
        half a draft
      </div>
    )
  }

  render(
    <MemoryRouter initialEntries={['/s1']}>
      <Navigator />
      <LayoutTreeCover>
        <KeptChatRoutes
          chat={<Route element={<Draft />} path="/:sessionId" />}
          pages={<Route element={<p>Library</p>} path="/artifacts" />}
        />
      </LayoutTreeCover>
    </MemoryRouter>
  )

  return { draft: composer().firstChild!, selection: window.document.getSelection()! }
}

// Left there, Chromium looks for a place to draw it past every element of the covering page, each frame.
describe.each(['/settings', '/artifacts'])('text caret and selection of a chat under %s', to => {
  const stay = (ms: number) => act(() => void vi.advanceTimersByTime(ms))

  beforeEach(() => vi.useFakeTimers())

  it.each([
    ['caret', 5, 5],
    ['selected text', 5, 7],
    ['text selected backwards', 7, 5]
  ])('takes the %s out, and has it back before the chat can be focused', (_, start, end) => {
    const seen: unknown[] = []

    const { draft, selection } = renderDraft(() => {
      const { anchorNode, anchorOffset, focusOffset } = window.document.getSelection()!

      seen.push([anchorNode, anchorOffset, focusOffset])
    })

    selection.setBaseAndExtent(draft, start, draft, end)
    act(() => go(to))
    stay(1_000)
    expect(selection.rangeCount).toBe(0)

    seen.length = 0
    act(() => go('/s1'))
    expect(seen).toEqual([[draft, start, end]])
  })

  it('puts it back while the chat still cannot take focus', () => {
    const { draft, selection } = renderDraft()
    const inert: boolean[] = []
    const addRange = selection.addRange.bind(selection)

    selection.collapse(draft, 5)
    act(() => go(to))
    stay(1_000)

    vi.spyOn(selection, 'addRange').mockImplementation(range => {
      inert.push(Boolean(composer().closest('[inert]')))
      addRange(range)
    })
    act(() => go('/s1'))

    expect(inert).toEqual([true])
    expect(composer().closest('[inert]')).toBeNull()
  })

  it('does not undo a selection made on the page meanwhile', () => {
    const { draft, selection } = renderDraft()

    selection.collapse(draft, 5)
    act(() => go(to))
    stay(1_000)
    selection.collapse(window.document.body, 0)
    act(() => go('/s1'))

    expect(selection.anchorNode).toBe(window.document.body)
  })

  it('leaves it alone on a visit too short to matter', () => {
    const { draft, selection } = renderDraft()

    selection.collapse(draft, 5)
    act(() => go(to))
    stay(100)
    act(() => go('/s1'))
    stay(1_000)

    expect([selection.anchorNode, selection.anchorOffset]).toEqual([draft, 5])
  })
})
