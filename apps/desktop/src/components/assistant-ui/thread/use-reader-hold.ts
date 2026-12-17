import { type RefObject, useCallback, useMemo, useRef, useState } from 'react'
import { type GetTargetScrollTop, useStickToBottom } from 'use-stick-to-bottom'

import { threadScrollEndTolerance } from '@/store/thread-scroll'

import { threadScrollDistanceFromElement } from './use-thread-bottom-follow'

// Browsers may quantize a requested scrollTop to a nearby device-pixel
// boundary. use-stick-to-bottom otherwise compares the lower actual value to
// the integer target forever, re-requesting the same instant scroll every
// frame. Treat a subpixel remainder as achieved; larger gaps still follow new
// streamed content normally.
export const SCROLL_TARGET_EPSILON_PX = 0.5

// True while the user holds a non-collapsed text selection inside the
// transcript. use-stick-to-bottom only pauses for a selection while the mouse
// button is still down — a selection that persists after mouse-up must also
// pin the viewport, or streaming growth yanks it out from under the user
// (#115464). A collapsed caret (or a selection outside the transcript, e.g.
// in the composer) never pins.
export function hasTranscriptTextSelection(scrollElement?: Element | null): boolean {
  if (typeof document === 'undefined') {
    return false
  }

  const selection = document.getSelection()

  // Check DOM range collapse before `selection.isCollapsed`: in Blink,
  // `DOMSelection.isCollapsed` triggers a synchronous style/layout update on a
  // dirty transcript even when the caret is collapsed in the composer.
  if (
    !selection ||
    selection.rangeCount === 0 ||
    (selection.rangeCount === 1 && selection.getRangeAt(0).collapsed) ||
    selection.isCollapsed
  ) {
    return false
  }

  if (!scrollElement) {
    return true
  }

  const { anchorNode, focusNode } = selection

  return Boolean((anchorNode && scrollElement.contains(anchorNode)) || (focusNode && scrollElement.contains(focusNode)))
}

export const resolveThreadScrollTarget: GetTargetScrollTop = (targetScrollTop, { scrollElement }) => {
  if (hasTranscriptTextSelection(scrollElement)) {
    return scrollElement.scrollTop
  }

  const currentScrollTop = scrollElement.scrollTop
  const remaining = targetScrollTop - currentScrollTop

  return remaining >= 0 && remaining <= SCROLL_TARGET_EPSILON_PX ? currentScrollTop : targetScrollTop
}

// The stick library also reports “at bottom” within 70px and re-locks on
// shrink. Neither means a reader has returned to the end. Gate its target
// synchronously (including pending animation frames), and publish the same
// decision to the jump button, paging and scrollback release.
export function useReaderHold(historical: boolean) {
  const [reading, setReading] = useState(false)
  const history = useRef(historical)
  history.current = historical
  const hold = useMemo<ReaderHold>(
    () => ({
      active: false,
      // Only a direct scroll can make a hold eligible for a near-tail send.
      // Restored offsets, selections and timeline jumps stay put.
      set(value, readerScroll = false) {
        this.readerScroll = readerScroll
        this.fold = false
        if (this.active !== value) {
          this.active = value
          setReading(value)
        }
      }
    }),
    []
  )
  const targetScrollTop = useCallback<GetTargetScrollTop>(
    (target, context) => {
      if (history.current || hold.active) {
        return context.scrollElement.scrollTop
      }
      return resolveThreadScrollTarget(target, context)
    },
    [hold]
  )

  // use-stick-to-bottom owns scrollTop (single writer): follow while locked,
  // escape on user scroll-up, re-lock at bottom. Snap instantly, not spring — a
  // spring can't tell live-token growth from a session-switch bulk relayout, and
  // chasing the latter reads as the view scrolling to random spots before
  // settling. Its refs hang off our own DOM so the sticky human bubbles survive.
  const stick = useStickToBottom({ initial: 'instant', resize: 'instant', targetScrollTop })
  const { scrollRef, scrollToBottom } = stick
  const isAtBottom = stick.isAtBottom && !reading

  // #115464: explicit snaps go through the same selection pin as the resize
  // follow above — without this a snap still flips isAtBottom and kicks an
  // animation while the user is selecting transcript text.
  const scrollToBottomUnlessSelecting = useCallback(
    (...args: Parameters<typeof scrollToBottom>) => {
      if (hold.active || hasTranscriptTextSelection(scrollRef.current)) {
        return undefined
      }

      return scrollToBottom(...args)
    },
    [hold, scrollRef, scrollToBottom]
  )

  const onFoldToggle = useFoldHold(hold, scrollRef)

  return { hold, onFoldToggle, reading, stick, isAtBottom, scrollToBottomUnlessSelecting }
}

/**
 * A reader who opens a "Worked for" line at the end of the chat reads down from it. Following the grown
 * bottom would scroll the line they pressed out of view, so the view holds, and lets go again when the
 * line leaves it at the end (it was closed, or its rows fit).
 */
function useFoldHold(hold: ReaderHold, scrollRef: RefObject<HTMLElement | null>): (opening: boolean) => void {
  return useCallback(
    opening => {
      if (opening && !hold.active) {
        hold.set(true, true)
        hold.fold = true
      }

      requestAnimationFrame(() => {
        const el = scrollRef.current

        if (hold.fold && el && threadScrollDistanceFromElement(el) <= threadScrollEndTolerance()) {
          hold.set(false)
        }
      })
    },
    [hold, scrollRef]
  )
}

export interface ReaderHold {
  active: boolean
  /** Held by opening a "Worked for" line, not scrolled since: the reader's next send follows again. */
  fold?: boolean
  readerScroll?: boolean
  set(value: boolean, readerScroll?: boolean): void
}
