# Web console

A page in your browser that shows what Ruby is doing: which models are loaded, who is using them, how fast they run and how much memory is left.
You can also try a chat, plan a setup and switch models there. It is off until you ask for it, and nothing it shows leaves your machine.

## Open it

The console belongs to `ruby serve`. It needs an API key, and a port of its own.

**Docker:**

```bash
read -rs API_KEY && export API_KEY      # type a key of your choice
docker run --rm -it --name ruby --device=/dev/kfd --device=/dev/dri --group-add video \
  --group-add $(getent group render | cut -d: -f3) --security-opt seccomp=unconfined --ulimit memlock=-1 \
  --network host -e API_KEY -v ~/models:/models ghcr.io/g0ldd1/ruby-gfx906:latest \
  serve --host 127.0.0.1 --port 8080 --console-port 8090
```

It needs `--network host`: the console only listens on the machine itself, and `-p` can't reach it inside a container.

**From a clone:** `python3 scripts/ruby.py serve --console-port 8090`, with the key in `API_KEY`, or in a file named by `API_KEY_FILE`.

Open <http://127.0.0.1:8090/> and enter the key. Your apps keep using port 8080.

**From another computer,** forward the port and open the same address there:

```bash
ssh -N -L 127.0.0.1:8090:127.0.0.1:8090 user@host
```

The page forgets the keys when you disconnect or close it.

## The pages

| Page | What it is for |
|---|---|
| **Overview** | Loaded models, running requests, speed, and each card's memory, load and temperature |
| **Models** | Your models and their files. With the admin key: check files, install a model, switch to another one |
| **Requests** | What is running and waiting. Move a request up or cancel it (admin key) |
| **Performance** | Prompt reading and writing speed, how much came from the cache, and how many drafts were accepted |
| **Playground** | A chat with any model: several turns, images, JSON and tool calls. Tool calls are shown, never run |
| **Settings** | Plan a setup and see whether it fits. With the admin key: save it for the next start, with a backup |
| **Diagnostics** | Checks of the machine, and a support report you can read before you share it |

- A dash means that Ruby doesn't have the figure. *Offline* means that what you see is old.
- *Reserved* memory is what Ruby planned for. The measured figure is everything on the card, other programs included.
- The support report has no file names, logs, prompts, replies or keys in it. Ruby uploads nothing.
- The Playground uses a slot like any other app, and can load a model.
- A model you install, and settings you save, are used from the next start of `ruby serve`.

The same figures in a terminal, with the key in `RUBY_API_KEY`:

```bash
ruby top --all --url http://127.0.0.1:8090
ruby doctor --support --url http://127.0.0.1:8090
```

## Allow changes

With the API key alone the page only looks and chats. To switch models, cancel requests, install models or save settings, start `ruby serve` with
`RUBY_MODEL_ADMIN=1` and a second, different key in `RUBY_MODEL_ADMIN_KEY`, and enter both on the page. Don't put the admin key in your apps.

With the console on, the older [load and unload calls](model-management-api.md) need the admin key too.

A switch changes which model answers requests that name none. What happens to running requests, and after a crash, is in
[queue, switching and recovery](router.md). A model that is loaded again has forgotten its cached chats, so they are read once more.
