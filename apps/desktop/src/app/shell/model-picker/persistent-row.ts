import type { ModelOptionProvider } from '@hermes/shared'

import type { PersistentControl } from '../model-edit-submenu'

/** Whether the backend lists *model* in the provider row's `persistent_models`: its endpoint's own catalog
 *  offers Persistent for that exact id (hermes_cli/inventory.py). Absent on official and older gateways. */
export function offersPersistent(provider: ModelOptionProvider, model: string): boolean {
  const offered = provider.persistent_models

  return Array.isArray(offered) && offered.includes(model)
}

/** The Persistent switch a model row shows. The chat's current model: exactly the owner's word, as before.
 *  Another model that offers it: an off switch whose ON picks that model and then turns Persistent on
 *  (`selectWithPersistent`). A primary draft arms the same switch locally until its first create. */
export function rowPersistentControl(
  row: { isCurrent: boolean; model: string; offered: boolean; provider: string },
  controller: {
    persistent?: PersistentControl
    selectWithPersistent?: (model: string, provider: string) => void
  }
): PersistentControl | undefined {
  if (row.isCurrent) {
    return controller.persistent
  }

  const select = controller.selectWithPersistent

  return row.offered && select
    ? {
        on: false,
        set: on => {
          if (on) {
            select(row.model, row.provider)
          }
        }
      }
    : undefined
}
