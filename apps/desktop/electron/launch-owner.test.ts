import assert from 'node:assert/strict'

import { test } from 'vitest'

import { restoresRemoteMachine } from './launch-owner'

test('the last used machine counts only in last-used mode, and a removed one falls back to the primary', () => {
  const connections = [
    { id: 'local', kind: 'local' },
    { id: 'office', kind: 'remote' }
  ]

  const restores = (over: object) =>
    restoresRemoteMachine(
      () => ({ connections, lastUsed: 'office', launchMode: 'last-used', primary: 'local', version: 2, ...over }) as never
    )

  assert.equal(restores({}), true)
  assert.equal(restores({ launchMode: 'primary' }), false)
  assert.equal(restores({ lastUsed: 'local' }), false)
  assert.equal(restores({ lastUsed: 'gone' }), false)
})

test('an unreadable registry counts as local', () => {
  assert.equal(
    restoresRemoteMachine(() => {
      throw new Error('unreadable')
    }),
    false
  )
})
