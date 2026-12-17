import { useMemo, useSyncExternalStore } from 'react'

import { contributionById, registry } from '@/contrib/registry'
import type { Contribution } from '@/contrib/types'

const subscribe = (notify: () => void) => registry.subscribeArea('panes', notify)

/** A title change in the workspace re-registers its pane. Only its own group
 *  and ancestor splits need to update, not every other zone in the window. */
export function usePaneIndex(ids: readonly string[]): ReadonlyMap<string, Contribution> {
  const snapshot = useMemo(() => {
    let previous: readonly Contribution[] | undefined
    let signature = ''
    let index = new Map<string, Contribution>()

    return () => {
      const area = registry.getArea('panes')

      if (previous !== area) {
        previous = area
        const panes = ids.map(id => contributionById(area, id)).filter(pane => pane !== undefined)
        // A plugin can re-register the same object. The registry gives each
        // registration a fresh numeric key, even within a single React batch.
        const next = panes.map(registry.registrationKey).join(',')

        if (signature !== next) {
          signature = next
          index = new Map(panes.map(pane => [pane.id, pane]))
        }
      }

      return index
    }
  }, [ids])

  return useSyncExternalStore(subscribe, snapshot, snapshot)
}
