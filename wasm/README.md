# Building your own WebAssembly programs with RaiSim

![Tank Survival, built with the SDK](../rsc/docs/image/tank_survival.jpg)

This folder shows how to build browser programs on RaiSim and Rayrai with the **RaiSim WebAssembly SDK**:
prebuilt RaiSim and Rayrai libraries for [Emscripten](https://emscripten.org), their headers, CMake packages
and a small page runtime. The SDK ships compiled WebAssembly objects only; the RaiSim and Rayrai sources are
not part of it. Your program is ordinary C++: the same source builds for the desktop against the native
packages and for the browser against the SDK.

| Example | What it shows |
| --- | --- |
| [`src/tank_survival`](src/tank_survival) | A tank survival game drawn by Rayrai: six levels with their own weather, six kinds of enemy vehicle in waves, five weapons, armor zones and ricochets, blast waves, craters, burning wrecks, a river to wade and a HUD, over photoreal rough terrain with grass, woods and distant hills. It becomes `tank_survival.html`. |
| [`src/crate_blast.cpp`](src/crate_blast.cpp) | RaiSim alone: a shell blows a crate stack apart. It runs under Node.js. |

## 1. Get Emscripten and the SDK

The SDK is built with Emscripten **4.0.0**; programs must use the same version.

```bash
git clone https://github.com/emscripten-core/emsdk.git
cd emsdk && ./emsdk install 4.0.0 && ./emsdk activate 4.0.0 && source ./emsdk_env.sh
```

Download `webassembly-sdk-<version>.zip` from the RaiSim release and unpack its folder here as `sdk/`:

```bash
cd raisim2Lib/wasm
unzip webassembly-sdk-<version>.zip && mv webassembly-sdk-<version> sdk
```

## 2. Build

Use a single-config CMake generator such as Ninja and set the build type to `Release`.

```bash
emcmake cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
```

## 3. Run

```bash
node build/crate_blast.js
python3 sdk/share/rayrai/web/serve.py --directory build
```

Open <http://localhost:8000/tank_survival.html> in a recent Chrome or Edge. The page needs WebGPU or WebGL 2
on the GPU (it draws with WebGPU when it can), WebAssembly JavaScript Promise Integration and cross-origin
isolation (`serve.py` sends the headers).

Aiming works as in a third-person shooter: click the view to capture the mouse, which then looks over the
tank's shoulder, and every round lands where the crosshair in the middle is; W/S drive, A/D turn, a left
click or Space fires, holding the right button aims down the sight (×3; the wheel zooms ×2–×8), the wheel
otherwise moves the camera, 1–5 pick a weapon (Q/E cycle), F lays smoke, C puts the camera behind the tank,
Esc frees the mouse and pauses, holding R restarts and H shows the help. Drive to the supplies under the light beams to pick up ammunition, repair
kits, reactive armor, missiles and artillery radios. Program arguments come from the page's `?arg=` parameters, for
example `tank_survival.html?arg=--autopilot&arg=--level&arg=4` lets the tank play the fourth level by itself.

On the desktop, configure without `emcmake` against the native RaiSim and Rayrai packages
(`-DCMAKE_PREFIX_PATH=<install>`); `ctest` then runs `tank_survival_test`, which checks game logic that needs
no window. The examples in `../examples` build the same game as `rayrai_tank_survival`.

The game reads its models and textures from `../rsc`; the page downloads them (273 files, about 110 MB)
before the game starts, with `rayrai_add_web_app(... ASSETS ...)`. `DESCRIPTION`, `URL` and `IMAGE` give the
page the tags that make a shared link show as a card; set `-DTANK_SURVIVAL_URL=` to the address you publish
it at. You can also play it on [raisim.com](https://raisim.com/games/tank-survival/). The
vehicles are Sketchfab models under CC BY 4.0, credited in
[`rsc/tank_survival/ATTRIBUTION.md`](../rsc/tank_survival/ATTRIBUTION.md); the rest is CC0. The desktop and
the web page build the same game: both plant pines and firs only (a broadleaf tree's mesh alone would be a
95 MB download).

## Compliant contact

The browser runs the same C++ simulations as the desktop examples, with
live plots and adjustable parameters. The scenes use primitives and need
no external models or textures. Use the full `raisim2Lib` checkout and an
SDK with the contact compliance APIs. Older SDKs skip these targets.

After configuring the Emscripten build above, run the following commands
from `raisim2Lib/wasm`.

```bash
cmake --build build -j12 --target contact_examples
python3 sdk/share/rayrai/web/serve.py --directory build
```

Open the path for a demo under `http://localhost:8000/`.

| Demo | Page |
| --- | --- |
| [Compliant Sphere Drop](../examples/src/rayrai/dynamics/rayrai_contact_drop.cpp) | `rayrai_contact_drop/rayrai_contact_drop.html` |
| [Per-Contact Stiffness](../examples/src/rayrai/dynamics/rayrai_contact_corners.cpp) | `rayrai_contact_corners/rayrai_contact_corners.html` |
| [Elastic Shear and Recovery](../examples/src/rayrai/dynamics/rayrai_contact_shear.cpp) | `rayrai_contact_shear/rayrai_contact_shear.html` |

To build one page, replace `contact_examples` with its target name, such
as `rayrai_contact_drop`. Each output folder includes the runtime, license
and notices. Append `?arg=--self-test` to a page URL to run the physics
check twice and print the measurements in the browser console.

## Your own program

```cmake
cmake_minimum_required(VERSION 3.20)
project(my_game CXX)
find_package(rayrai CONFIG REQUIRED PATHS "${CMAKE_CURRENT_SOURCE_DIR}/sdk" NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH)

add_executable(my_game main.cpp)
rayrai_add_web_app(my_game TITLE "My game")           # links rayrai::rayrai and writes my_game.html
target_link_options(my_game PRIVATE "--embed-file=${CMAKE_CURRENT_SOURCE_DIR}/assets@/assets")
```

- `raisim::raisim` is RaiSim alone; `rayrai::rayrai` adds the renderer and links RaiSim. Both set the
  compile and link options their libraries were built with (`-pthread`, `-fwasm-exceptions`, `-msimd128`).
- `rayrai_add_web_app()` builds `<target>.mjs` and `.wasm`, writes `<target>.html`, and copies the page
  runtime next to them: `rayrai-app.mjs` (loads the program and runs `main()` on the canvas),
  `graphics.mjs` (Rayrai's WebGPU and WebGL 2 backends), `touch-input.mjs`, `gpu-check.mjs` (picks WebGPU or
  WebGL 2 on the GPU, and stops with setup steps when neither draws on the GPU), `wasm-main.mjs` (starts
  `main()` through `raisim_web_main`) and `isolation-worker.js`.
- A Rayrai program opens its window with `ExampleApp` (`rayrai/example_common.hpp`) exactly as on the
  desktop. `main()` owns the page's main thread; `ExampleApp::endFrame()` yields to the browser once a frame.
- Files reach the program through Emscripten's `--embed-file` or `--preload-file`, or are written into its
  file system from JavaScript.
- To start a program from your own page, import `runRayraiApp()` from `rayrai-app.mjs`.

Serve the build folder over HTTPS (or localhost) with `Cross-Origin-Opener-Policy: same-origin` and
`Cross-Origin-Embedder-Policy: require-corp`; hosts that cannot send headers get them from
`isolation-worker.js`, which the page installs. Serve `.wasm` as `application/wasm`.

## License

The SDK is under the RaiSim WebAssembly license (`sdk/LICENSE.txt`):

- **Who may distribute:** academic users only (the eligibility of its clause 2), and only for academic
  research or teaching. Commercial users may build programs for evaluation but not distribute them.
- **What may be distributed:** your program. Never the SDK, its libraries or headers, or RaiSim and
  Rayrai on their own.
- **Notice:** every distribution must state clearly that the program is built with RaiSim and Rayrai under
  the RaiSim WebAssembly license, and include the license and the third-party notices.

`rayrai_add_web_app()` and `raisim_web_add_license()` copy `raisim-license.txt` and
`raisim-third-party-notices.txt` next to the program. The generated page shows the notice with links to
both; keep it, or show an equivalent notice on your own page. Anything else needs a separate license from
RaiSim Tech Inc. (raisim@raionrobotics.com).
