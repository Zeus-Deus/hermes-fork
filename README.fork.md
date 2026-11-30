# Hermes Agent, with a few fixes on top

This is **official [Hermes Agent](https://github.com/NousResearch/hermes-agent)** (the latest
stable release from Nous Research) **plus a short list of fixes and small features** that are
waiting to land upstream. Nothing else is changed. The official README follows further down,
unchanged.

**It works with everything official:** the official iOS app, Hermes Desktop, the CLI,
messaging platforms and Nous Portal login talk to it exactly as they talk to official Hermes.
Every patch has to pass two rules before it gets in:

1. **You can go back to official at any time and lose nothing.** Chats, profiles, skills, memory,
   settings and logins stay where they are, and official Hermes reads and continues them. (Each
   build is tested for exactly that: chats written by the build are opened and continued by
   official after switching back.)
2. **The official apps keep working.** Nothing an app receives is changed.

What is in the current build, with a link to each upstream pull request: **[PATCHES.md](PATCHES.md)**.

## Install, switch, switch back

| You have | You want | Run |
|---|---|---|
| nothing (new machine) | this build | `curl -fsSL https://raw.githubusercontent.com/Zeus-Deus/hermes-fork/tools/device/install.sh \| bash` |
| official Hermes | this build | `curl -fsSL https://raw.githubusercontent.com/Zeus-Deus/hermes-fork/tools/device/to-fork.sh \| bash` |
| this build | official Hermes | `curl -fsSL https://raw.githubusercontent.com/Zeus-Deus/hermes-fork/tools/device/to-official.sh \| bash` |

- Switching is in place: nothing is uninstalled, reinstalled or deleted. Your data in
  `~/.hermes` is kept; the switch only changes where this install takes its updates from (one
  setting per profile and the git origin) and then runs the normal Hermes update.
- After switching back to official, the machine updates from Nous Research's own releases like
  any official install. A few traces stay behind and do no harm (old build tags in the git
  history, the update-channel setting written as `stable`).
- On this build, **Hermes updates** come through the normal update buttons and `hermes update`
  and bring the newest build of this repository. That is the Hermes backend on the machine;
  the iOS app itself still updates from the App Store, and a separately installed Desktop app
  from its own source.
- Keep a copy of `to-official.sh`. It switches back even when this repository no longer exists.
- Never needed, and never run it to "clean up": `hermes uninstall`.
- Desktop's "what's new" and commit links point at the official repository, so for a build they
  can show nothing or the notes of the official release. The notes of a build are on this
  repository's Releases page.

## Versions

Each build is named after the official release it is based on, for example
**Hermes 0.23.5-fork.2**: official 0.23.5, second build on top of it. The count starts again
at 1 when Nous Research ships a new version. On a device, `hermes --version` shows the official
version plus the number of patches, for example `0.23.5+31` (one commit per patch).

When official ships a new release, a new build follows once the patches are carried over and
tested. Fixes that official has taken are dropped from the list. When the list is empty there is
no reason left for this build: switch back to official.

Maintaining the build (patch queue, tests, releases): [MAINTAINING.md](MAINTAINING.md).
