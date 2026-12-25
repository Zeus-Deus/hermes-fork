import { useAuiState } from '@assistant-ui/react'
import { useRef } from 'react'

import { isDelivery } from '@/components/assistant-ui/thread/activity-runs'
import { keepsWhenWorkFolded } from '@/lib/tool-render-class'

import { completedSuccessfully, isCardTool, isSilentTool, type ToolPart } from './fallback-model'
import { toolCardName } from './tool-step'

// Still a row, not a card: an approval can stand in for a pending call alone, never for the
// failure or the finished calls beside it.
export const SINGLE_STEP = '\u0001'

// The name the run splitter classifies a part by. Keep only the visibility bit, not the receipt
// text, in the selector key.
const KEEP_KEY_SUFFIX = '\u0001keep'

export function toolGroupPart(key: string): { keep: boolean; toolName: string } {
  const keep = key.endsWith(KEEP_KEY_SUFFIX)

  return { keep, toolName: keep ? key.slice(0, -KEEP_KEY_SUFFIX.length) : key }
}

interface GroupName {
  /** The name when every call is grouped alike. */
  key: string
  /** The name when a call that is not plain finished activity stands alone (`SINGLE_STEP`). */
  split: string
}

// Parts are immutable: a call that changes is a new object.
const groupNames = new WeakMap<object, GroupName>()

function groupName(part: ToolPart): GroupName {
  const known = groupNames.get(part)

  if (known) {
    return known
  }

  const toolName = toolCardName(part.toolName, part.args)
  const key = keepsWhenWorkFolded({ result: part.result, toolName }) ? `${toolName}${KEEP_KEY_SUFFIX}` : toolName
  const alone = !isCardTool(toolName) && (isSilentTool(toolName) || isDelivery(part) || !completedSuccessfully(part))
  const name = { key, split: alone ? SINGLE_STEP : key }
  groupNames.set(part, name)

  return name
}

/**
 * The names of a tool group's calls, joined: assistant-ui compares selector results with `Object.is`,
 * so a fresh array would re-render the whole group on every text delta. It also re-runs selectors
 * several times per update, so the answer is kept for as long as the parts are the same array.
 */
export function useToolGroupNames(startIndex: number, endIndex: number, splitSteps: boolean): string {
  const last = useRef<null | { names: string; parts: unknown; scope: string }>(null)

  return useAuiState(state => {
    const { parts } = state.message
    const scope = `${startIndex}:${endIndex}:${splitSteps}`

    if (last.current?.parts === parts && last.current.scope === scope) {
      return last.current.names
    }

    const names = parts
      .slice(Math.max(0, startIndex), endIndex + 1)
      .map(part => {
        if (part.type !== 'tool-call') {
          return ''
        }

        const { key, split } = groupName(part as ToolPart)

        return splitSteps ? split : key
      })
      .join('\u0000')

    last.current = { names, parts, scope }

    return names
  })
}
