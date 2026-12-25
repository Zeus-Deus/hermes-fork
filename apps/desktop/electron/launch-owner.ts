import type { ConnectionRegistry } from './connection-registry'

/**
 * "Open the last used machine" points at another machine: the renderer moves the window there right after it
 * opens (`initializeConnectionsRegistry`), though its first connection is still to this computer. Such a launch
 * must not start on this computer's saved chats. An unreadable registry counts as local, like the boot after it.
 */
export function restoresRemoteMachine(read: () => ConnectionRegistry): boolean {
  try {
    const { connections, lastUsed, launchMode, primary } = read()

    if (launchMode !== 'last-used') {
      return false
    }

    const entry =
      connections.find(connection => connection.id === lastUsed) ??
      connections.find(connection => connection.id === primary)

    return entry !== undefined && entry.kind !== 'local'
  } catch {
    return false
  }
}
