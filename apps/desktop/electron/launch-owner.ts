import { type ConnectionRegistry, LOCAL_CONNECTION_ID } from './connection-registry'
import { type DesktopProfileRoute, resolveDesktopConnectionRequest } from './desktop-profile'
import type { WindowConnectionRoute } from './window-connection-route'

export interface LaunchOwner {
  profile: string
}

export interface LaunchOwnerDeps {
  defaultRoute: () => DesktopProfileRoute | null
  /** One remote gateway serves every route that names no connection. */
  globalRemoteActive: () => boolean
  primaryProfile: () => string
  profileHasRemoteOverride: (profile: string) => boolean
  /** With no route chosen, the renderer moves this window to another machine right after it opens. */
  restoresRemote: () => boolean
}

/** "Open the last used machine" points at another machine (the renderer's `initializeConnectionsRegistry`). */
export function lastUsedIsRemote({ connections, lastUsed, launchMode, primary }: ConnectionRegistry): boolean {
  if (launchMode !== 'last-used') {
    return false
  }

  const entry =
    connections.find(connection => connection.id === lastUsed) ??
    connections.find(connection => connection.id === primary)

  return entry !== undefined && entry.kind !== 'local'
}

/**
 * The profile a main window is about to boot on, when that is certain to be this computer; null
 * otherwise. The renderer paints that profile's saved chat list before the backend answers, so a
 * window headed for a remote machine must get null: it would show this computer's chats as that
 * machine's. Same ladder as the renderer's first dial (`getWindowBackend`): the explicit default,
 * then the window's own route, then the primary profile.
 */
export function resolveLaunchOwner(source: WindowConnectionRoute | null, deps: LaunchOwnerDeps): LaunchOwner | null {
  const chosen = deps.defaultRoute()

  if (!chosen && !source && deps.restoresRemote()) {
    return null
  }

  const { connectionId, profile } =
    chosen ?? resolveDesktopConnectionRequest(undefined, source, deps.primaryProfile())

  const local = connectionId
    ? connectionId === LOCAL_CONNECTION_ID
    : !deps.profileHasRemoteOverride(profile) && !deps.globalRemoteActive()

  return local ? { profile } : null
}

interface LaunchOwnerIpcMain {
  on(channel: string, listener: (event: { returnValue: unknown; sender: { id: number } }) => void): void
}

/** Answered synchronously, like the local skin: the first render needs it. */
export function registerLaunchOwnerIpc(
  ipcMain: LaunchOwnerIpcMain,
  isMainWindow: (senderId: number) => boolean,
  windowRoute: (senderId: number) => WindowConnectionRoute | null,
  deps: LaunchOwnerDeps
): void {
  ipcMain.on('hermes:launch-owner', event => {
    try {
      event.returnValue = isMainWindow(event.sender.id) ? resolveLaunchOwner(windowRoute(event.sender.id), deps) : null
    } catch {
      // An unreadable connection file: the loading screen stays until the real answer.
      event.returnValue = null
    }
  })
}
