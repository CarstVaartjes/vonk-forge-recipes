# vonk-sweep on the NAS

The hardware sweep runs as its own compose project, `vonk-sweep`, on the UGREEN NAS. It is
owner tooling: it is not part of the vonk-forge compose, the installers or the catalog, and
it reaches the Controller only as a client (vonkctl and the gateway), over the tailnet.

- `Dockerfile`: the toolchain only (uv, Python 3.14, git, gh, ffprobe, tini). It holds no
  sweep code and no secrets. `.github/workflows/sweep-image.yml` builds it on main for
  amd64 and arm64 and pushes `ghcr.io/carstvaartjes/vonk-forge-sweep:latest`.
- `bootstrap.sh`: keeps a clone of this repository in the `cache` volume, resets it to
  `origin/main` before every process and runs one `tools/sweep-recipes serve` cycle. It
  falls back to the last commit that ran for 15 minutes when main crash-loops. On first
  start it installs vonkctl from the signed dev channel, logs in with the admin password
  and mints the gateway client key into `state/secrets/`.
- `compose.yaml`: the sweep plus a Tailscale sidecar (`tag:vonk-sweep`). The sidecar
  gives the sweep an HTTP proxy onto the tailnet and serves `state/public/` at
  `https://vonk-sweep.<tailnet>.ts.net/status.html`.

Sweep fixes, definitions, Python pins and vonkctl update themselves without a
redeploy. Only a toolchain change needs a new image: UGREEN Docker app, project
`vonk-sweep`, Redeploy with "pull latest image".

## One-time setup (owner)

1. **Image.** After the first `Sweep image` workflow run on main, open the
   `vonk-forge-sweep` package settings on GitHub and set its visibility to **public**.
   The NAS then pulls it without a registry credential. The image contains no code
   and no secrets.
2. **Tailscale.** Create an OAuth client with the *Auth Keys: write* scope for tag
   `tag:vonk-sweep`, and add that tag to `tagOwners`. Add grants so that
   `tag:vonk-sweep` can reach the Controller's gateway on port 443 and your own devices
   can reach `tag:vonk-sweep` on port 443 (the status page).
3. **GitHub.** Create a fine-grained personal access token for
   `CarstVaartjes/vonk-forge-recipes` only, with *Contents*, *Pull requests*,
   *Workflows* and *Actions* set to read and write. Evidence PRs stay authored by you.
   *Workflows* lets a pushed main merge carry workflow files, and *Actions* lets the
   sweep dispatch the upstream checks.
4. **Files.** In UGREEN Files, create `/volume1/docker/vonk-sweep/` with:
   - `secrets/github-token`: the token from step 3.
   - `secrets/tailscale-oauth-client-secret`: the OAuth client secret from step 2.
   - `secrets/controller-admin-password`: the Controller admin password. The sweep logs in
     with it when its CLI token is missing or expired.
   - `secrets/controller-url`: `https://vonk-forge.<tailnet>.ts.net`. It is not
     secret, but the tailnet name stays out of this public repository.
   - `state/pause`: an empty file, so the sweep starts paused. Creating `state/` yourself
     keeps the folder yours, so you can later delete the files the sweep writes there.
5. **Project.** In the UGREEN Docker app, create a project named `vonk-sweep` in
   `/volume1/docker/vonk-sweep` from `deploy/sweep/compose.yaml`, and start it.
6. **Paused checks.**
   - The `sweep` log shows `minted the gateway client key` and `serve at <commit>`.
   - The status page answers at `https://vonk-sweep.<tailnet>.ts.net/status.html`.
   - In the `sweep` container terminal, run
     `GH_TOKEN=$(cat /run/secrets/github-token) /cache/src/tools/sweep-recipes publish-evidence --state-dir /state`.
     It must open or update the evidence PR and arm auto-merge, which proves the token's
     permissions. Any other GitHub command in the terminal needs the same `GH_TOKEN`
     prefix: only the supervisor's own processes have it.
7. **Hand over from the laptop.** Two sweeps must never run at once.
   - Send `kill -TERM` to the laptop sweep's Python process. It detaches and leaves its
     loads running. The Claude session disables its liveness and status crons.
   - Stop the `vonk-sweep` project.
   - In `state/`, delete everything the paused run wrote except `secrets/`, `public/` and
     `pause`.
   - Copy the laptop `sweep-state/` into `state/` over SMB, without `run.lock`.
   - Start the project again; it is still paused.
8. **Start.** Delete `state/pause`. The NAS sweep adopts the loads that are in flight.
   Accept the cut-over once you have seen all of these:
   - an adopted load reaches a verdict;
   - an evidence PR opened from the NAS merges;
   - a recipe merge makes the sweep refetch its source (exit 75) and test that recipe;
   - a Redeploy in the middle of a load loses nothing.

## Operation

- **Restart, Redeploy or NAS reboot.** Each one is a detach: the sweep saves and exits,
  and the loads keep running. The next process adopts them, so a restart costs seconds,
  not a load.
- **Stop for longer.** Create `state/pause` and wait until the status page shows the
  sweep has left the fleet (owner profile 1 restored). Then stop the project. Delete the
  file to resume.
- **Owner window (soak or fault).** With `state/pause` present, run the window from the
  `sweep` container terminal (`/cache/src/tools/sweep-recipes soak …`).
- **Rotate a secret.** Replace the file in `secrets/`. The GitHub token and the
  admin password are read again at the next process; the Tailscale secret is used only
  for the first login.
- **Roll back to the laptop.** Either stop the project, copy `state/` back and start
  the laptop launcher, which adopts the loads; or pause first, wait until the sweep has
  left the fleet, then stop the project and copy the state back.

Files the sweep writes in `state/` belong to root. Over SMB you can read them, and you
can delete them because `state/` is yours, but you cannot edit them.
