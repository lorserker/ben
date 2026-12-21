# Bridge Engine

This is a game engine for [bridge](https://en.wikipedia.org/wiki/Contract_bridge).
It can be used as a robot player, to do analysis, or to develop AI for bridge.

The engine is built using machine learning (neural networks) and a double dummy solver: [bridge-solver](https://github.com/BSalita/bridge-solver) where its library is shipped, otherwise [DDS](https://github.com/dds-bridge/dds) through the `dds3` Python extension (see [src/ddsolver/README.md](src/ddsolver/README.md)).

To get a first impression of how the engine plays, please take a look at the [demo](https://lorserker.github.io/ben/demo/demo.html), or watch the bridge streamer Peter Hollands [demo the robot](https://www.youtube.com/watch?v=onG_V7vwxUk&t=150s) on IntoBridge.

For a few examples of how you can use the engine for analysis or development, see the [tutorials](#tutorials).

If you like the software, please consider making a donation to support the developers.

[![Donate](https://img.shields.io/badge/Donate-PayPal-green.svg)](https://www.paypal.com/donate/?business=Z7G6CCTFK2XXS&no_recurring=0&currency_code=EUR)

## Getting Started

### Installation

The engine runs on **Python 3.12**, with the neural networks using TensorFlow 2.21.0 (Keras 3.15.x). All platforms standardise on Python 3.12.

The recommended way of installing is in a [conda environment](https://docs.conda.io/en/latest/miniconda.html) (see [conda_setup.sh](conda_setup.sh)), but it can also be run in a plain `venv` / system Python 3.12 via `pip install -r requirements.txt`.

For __Windows__ users: After installing anaconda, you  will have a new application called "Anaconda Prompt". Henceforth, you will have to run all commands in "Anaconda Prompt" not in "cmd". The title bar of your command prompt window should read *"Administrator: Anaconda Prompt (Miniconda3)"*

After installing conda, execute the commands in the [conda_setup.sh](conda_setup.sh) script to create an environment and install the dependencies.

The bridge engine was developed on Linux. It will likely work on any other platform which runs Python, but was only tested on Windows 10 and Windows 11 and Mac M1/M2.

For __Mac M1/M2__ users: you need to install [Homebrew](https://brew.sh/) if you don't have it already, then `brew install boost`.

For __Ubuntu__ users: you might have to install libboost using `sudo apt install libboost-thread-dev`.

> **Double-dummy solver:** Since 0.9.0.4 BEN solves with **bridge-solver** when its library is there (prebuilt under `bin/bsolver/` for windows-x64, linux-x64, linux-arm64 and macos-arm64), and with the `dds3` extension (DDS 3) otherwise. `BEN_DDS=dds3` or `BEN_DDS=bsolver` forces one. The `dds3` copies are vendored per platform under `bin/dds3-win/`, `bin/dds3-linux/`, `bin/dds3-darwin/` and are loaded automatically. Each is a compiled extension **locked to Python 3.12**; to use a different Python or build for an unsupported platform, see [src/ddsolver/README.md](src/ddsolver/README.md). The `libdds` libraries kept under `bin/` are used only by the BGADLL/PIMC engine.

#### Running natively on Linux (including WSL)

Docker users need to do nothing — the image is built on Ubuntu 24.04 / Python 3.12. For a **native** (non-Docker) Linux install, note that the vendored native libraries require:

- **glibc ≥ 2.34** — i.e. Ubuntu 22.04+, Debian 12+, RHEL 9+, Fedora 35+. `bin/dds3-linux/_dds3.so` itself needs only glibc 2.25; the 2.34 floor comes from `libEPBot.so` (BBA) and `BGADLL.so` (PIMC). On an older distro they fail to load with `version 'GLIBC_2.34' not found`.
- **Python 3.12** — the `dds3` extension is locked to the CPython minor version.

**WSL quick start (Ubuntu 24.04)** — the simplest way to run/test the Linux build outside Docker.

Fully automated, from **Windows PowerShell** in the repo root — [setup_wsl.ps1](setup_wsl.ps1) installs the distro (if needed) and then runs the Linux provisioning inside it:

```powershell
powershell -ExecutionPolicy Bypass -File setup_wsl.ps1
```

(First run installs `Ubuntu-24.04` and opens its one-time username/password setup; complete that and re-run the script. If the distro already exists it provisions straight away.)

Or do it in two steps — install the distro once on Windows, then run the setup script inside it:

```powershell
wsl --install Ubuntu-24.04        # Windows; installs alongside any existing distro
```
```bash
# Inside Ubuntu 24.04 - the repo on your Windows drive is at /mnt/<drive>/...
cd /mnt/d/GitHub/ben && bash setup_linux.sh
```

[setup_linux.sh](setup_linux.sh) is idempotent and does everything: system packages (incl. `python3-gdbm`), a Python 3.12 venv at `~/ben` with `requirements.txt`, and the .NET runtime for the ACE/BBA engines. When it finishes:

```bash
source ~/ben/bin/activate        # or 'ben-activate' in a new shell
cd /mnt/d/GitHub/ben/src
python game.py --boards ../Challenges/martens_declarer_first10.pbn --auto true
```

### Running the Web App

The engine has a (very basic) UI which enables you to play as a human agains three bots and then review the games you played.

The app runs in the browser, and the service has two components: (1) "appserver" which serves the UI through http, and (2) "gameserver" which serves the API to interface with the bots through websockets.

Following are instructions to start the service:

First, make sure that you are located in the `src` directory

```bash
cd src
```

Activate the conda environment

(If you are on __Windows__, make sure that you are in the *"Anaconda Prompt"*, not in the default Windows command prompt)

```bash
conda activate ben
```

Start the game server

(If you are on __Windows__ you  can omit `sudo` from the following commands)

```bash
python gameserver.py
```
By default you will just get random boards, but you can start the server with a parameter, and read boards from a file:

```bash
python gameserver.py --boards file.pbn
```
Only pbn and BEN's own internal format is supported (See input.ben)
adding --boardno will start from that number in the file.

And start the app server

```bash
cd frontend
python appserver.py
```

Now you can use the browser to navigate to `http://127.0.0.1:8080/home`
There will be a link "Play now". If you click that, a new board will be started and you can start playing bridge (you are South).
After playing a hand, a link to an analysis page will appear on the home page. The UI was tested on Firefox, Chrome and Android.

![image](ben_screenshot.png)

#### Running the Web App using container (Linux & Windows WSL2 ...)

It could be tricky to setup them all correctly in your environment, container env (like `docker`, `podman`) is another choice. 

`ghcr.io/lorserker/ben` [container package](https://github.com/lorserker/ben/pkgs/container/ben) is auto generated for each release. Inside it will execute the [start_ben_all.sh](start_ben_all.sh) to start above scripts automatically.

````
$ podman run --rm -it -p 8080:8080 -p 4443:4443 -p 8085:8085 ghcr.io/lorserker/ben  # <CTRL-C> to stop
Reading deals from: /app/src/gamedb
Bottle v0.12.25 server starting up (using GeventServer())...
Listening on http://0.0.0.0:8080/
Hit Ctrl-C to quit.
...
Playing random deals or deals from the client
models loaded
Listening on port:  4443
````

The container exposes three services:
- **Web UI**: http://localhost:8080 - Play bridge in your browser
- **WebSocket**: ws://localhost:4443 - Real-time game server
- **REST API**: http://localhost:8085 - API for bidding, play, and analysis (see [README-api.md](README-api.md)) 

`ghcr.io/lorserker/ben-cardbot` is the slim card-play image ([Dockerfile.cardbot](Dockerfile.cardbot)):
cardbot plays `/lead` and `/play` on port 8085, with no `/bid` and no TensorFlow. It is published for
`linux/amd64` and `linux/arm64` under one version tag (arm64 since 0.9.0.8), and has no `:latest`, so pin
the version. `DDS_MAX_THREADS` sets the solver's thread count without a conf file of your own; set it on a
small host, because inside a container every host core counts even when `--cpus` caps the container:

````
$ docker run -d -p 8085:8085 -e DDS_MAX_THREADS=1 ghcr.io/lorserker/ben-cardbot:0.9.0.10
````

Its settings are in [src/config/cardbot_api.conf](src/config/cardbot_api.conf); to change them, mount your own
copy over it (`-v $PWD/cardbot_api.conf:/app/config/cardbot_api.conf`). Two of them decide how cardbot picks its cards:
- `lead_carding` (`[cardbot]`): `True` = cardbot picks the suit of the opening lead and BEN's lead conventions pick
  the card in it (`[lead]` `lead_from_pips_nt` / `lead_from_pips_suit` for a small card, the top of a touching
  sequence for an honour), as BENCB in gameapi.py leads. `False` = cardbot's own card, chosen double dummy, which
  follows no agreement.
- `own_pick_declaring` / `own_pick_defending` (`[cardbot]`): `False` = BEN scores cardbot's worlds as IMPs or
  matchpoints, as BENCB does (the request's `matchtype`, else `[models]` `matchpoint`). `True` = cardbot picks
  each card on its own raw score. The opening lead counts as defending. By default declarer play is scored
  (`False`) and the lead and defence are cardbot's own (`True`).

**This setting changes what your opening lead's card means.** If your robot plays in Brill's dailies, tell Brill
which one you chose so that your partner reads your leads correctly: with `lead_carding = True` your leads follow
BEN-21GF's carding, with `False` only the suit of your lead carries meaning.

You can build it locally like below to test local changes. New Mac is ARM based (not x86), you need to build locally as well.

````
$ podman build -t ben .
$ podman run --rm -it -p 8080:8080 -p 4443:4443 ben
````

If you want to debug in container env, then you need to map code repo into it, `-v $PWD:/app`.

### Tutorials

The tutorials serve as illustration of the engine's API and functionality, and should be helpful as a starting point if you would like to use the engine in a more customized way for analysis or for development.

The examples run in jupyter notebooks, but it's also possible to just read them without installing anything.

- __[Bidding](src/examples/Bidding.ipynb)__ shows how you can use the engine to bid hands and to sample hands which are consistent with a given auction
- __[Opening Leads](src/examples/OpeningLead.ipynb)__ illustrates how the engine "decides" which card to lead
- __[Card-by-card Analysis](src/examples/CardByCardAnalysis.ipynb)__ this example shows how the engine can go through an already played hand, analyse every bid made and every card played, and find possible mistakes. You can also give it a hand you played on BBO to see what the engine "thinks" about your play

## Play against itself and against other bots

To make the engine play against itself, execute this command:

```bash
python game.py
```

After each board, it's possible to go through the play using the web UI.

You can send a PBN-file as parameter, when starting the game.

To make the engine play against other bots:

First run the [bridge monitor](http://www.wbridge5.com/bm.htm) table manager server.

Then, run the command below to connect to the table manager using the [blue chip bridge protocol version 18](https://web.archive.org/web/20210514012054/http://www.bluechipbridge.co.uk/protocol.htm)

```
python table_manager_client.py --host 127.0.0.1 --port 2000 --name BEN --seat North
```

that will connect to the table as North - the other seats can be taken similarly.

## What the engine cannot do (yet)

Below is a list of features which aren't implemented in this engine yet, but you would probably expect them from a bridge robot:

- can't understand explanations of bids
- can't use or interpret defensive signals
- isn't deployed as a service which you could play with on the internet (you have to install it to use it)

## Articles

- [Free and Open Source Bridge AI Engine Released](https://bridgewinners.com/article/view/free-and-open-source-bridge-ai-engine-released/)
- [Bridge AI: How Neural Networks Learn to Bid](https://bridgewinners.com/article/view/bridge-ai-how-neural-networks-learn-to-bid/)
- [Meet Ben, a Bridge AI with a Difference](https://greatbridgelinks.com/meet-ben-a-bridge-ai-with-a-difference/)

## License

BEN is licensed under the [GNU GPLv3](LICENSE). The model files in `models/` are covered by the same GPLv3 license as the code.

## How to cite

```
@misc{Dali2022,
  author = {Dali, Lorand},
  title = {Bridge Engine},
  year = {2022},
  publisher = {GitHub},
  journal = {GitHub repository},
  howpublished = {\url{https://github.com/lorserker/ben}},
}
```
## Using Mac
On Mac i use python3 and pip3

## Discord
You are welcome to join our Discord server "Bridge Engine Development" at https://discord.gg/xmAAgNSyHT 