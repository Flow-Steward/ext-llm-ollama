# Ollama LLM Provider for Flow Steward

Run Flow Steward agents with models from Ollama's hosted API or an Ollama server you operate using Ollama LLM Provider. Discover the server's models, select the ones you need and add those that pass Flow Steward's capability verification to the model catalog. You can then choose a model for an agent or use it as a project's default.

The provider uses Ollama's model-list, model-information and chat APIs. It supports conversations, tool calls with result replay, and schema-guided structured responses. Structured responses use a forced-tool approach, with the local Ollama format option supplied as well. Returned messages, tool calls and usage information are passed back to Flow Steward.

Use it when you want agents backed by Ollama cloud models or by models running on your own infrastructure. The extension does not install Ollama or download model weights. Models must meet Flow Steward's chat, tool-use and structured-output requirements; appearing in discovery does not guarantee enablement. Hosted access depends on your API key, plan and quota. A private server must be reachable from Flow Steward's runtime and permitted by the host's network policy.

- Extension id: `flowsteward.ollama-remote`
- Kind: `tool_provider` with the `llm_provider` contract (`llm_provider_extension_v1`)
- Runs as an ordinary Flow Steward extension subprocess. There is no separate
  service to deploy, no runtime URL and no runtime token.
- Needs Flow Steward's extension host contract 1.3.0 or newer
  (`runtime.compatibility.platform_min: 1.3.0`); an older host marks the bundle
  incompatible. 1.2.0 reads `connection_config_defaults`; 1.3.0 shows the help
  text under each setting (`connection_config_help`, `provider_secret_help`).
- Declares its default Base URL (`connection_config_defaults.upstream_base_url:
  https://ollama.com`), so Flow Steward treats an empty Base URL and
  `https://ollama.com` as the same setting: saving either keeps verified models.

## Requirements

This release speaks the host contract `extension_host_v2` with its final
execution scope (`group_id`, `for_each_id`, `step_id`, `step_execution_id`)
and is built on `flowsteward-extension-sdk` 0.4.0. A request with another
contract, a missing scope key, or both a Group and a For each as its owner is
refused (`invalid_host_envelope`) before Ollama is called. Install it on a Flow
Steward Core that speaks this contract; an older Core does not run it.

Logo: `icon.png` uses the official Ollama mark. See [BRANDING.md](BRANDING.md)
for its source and attribution.

## Setup

1. Install the extension from the Marketplace (or **Install extension from
   file** with the release ZIP).
2. Open the extension page. The **LLM provider** panel asks for:

   | Field | Required | Meaning |
   | --- | --- | --- |
   | **Base URL** (`upstream_base_url`) | no | Leave empty for Ollama's hosted API, `https://ollama.com`. For your own server, its address, e.g. `https://ollama.example.com`, or `http://host.docker.internal:11434` for an Ollama on the machine running Flow Steward (see [Self-hosted Ollama](#self-hosted-ollama)). |
   | **API key** (`api_key`) | no | Your key from [ollama.com/settings/keys](https://ollama.com/settings/keys). The hosted API needs one; a self-hosted server usually does not. |

   The key is stored encrypted, scoped to your Flow Steward account, and only
   reaches this extension when it calls Ollama. It is sent as
   `Authorization: Bearer <key>`.
   ### Which Base URL to enter

   The Base URL is the **address of the Ollama server only**. The extension adds
   Ollama's paths (`/api/tags`, `/api/show`, `/api/chat`) itself.

   | Where your models run | Base URL | API key |
   | --- | --- | --- |
   | Ollama's hosted API (ollama.com) | leave empty, or `https://ollama.com` | required |
   | Your Ollama on a public address | `https://ollama.example.com` | only if your server checks one |
   | Ollama on the computer running Flow Steward (Docker) | `http://host.docker.internal:11434` | no; an administrator allows this address, see [Self-hosted Ollama](#self-hosted-ollama) |
   | Ollama on another machine in your network | `http://192.168.1.20:11434` | no; an administrator allows this address |

   Not a Base URL: `https://ollama.com/api/chat`, `https://ollama.com/api`,
   `https://ollama.com/v1`, `http://localhost:11434/v1/chat/completions`. These are
   endpoint addresses from Ollama's API docs and OpenAI-style examples. If you
   paste one, the extension strips `/api…` or `/v1…` and uses the server
   address, so it still works. `http://localhost:11434` does not reach your
   computer: inside Docker, `localhost` is the Flow Steward container.

3. Click **Discover models** to load the model list.
4. Tick the models you want. Flow Steward verifies each one (see below) and
   enables it once it passes.
5. Choose a verified model on an agent, or set it as a project's default model.

## How models are listed

`llm.list_models` reads `GET /api/tags`, then `POST /api/show` for each model on
the page, to learn its capabilities:

- a model whose `/api/show` lists `tools` is offered with `chat`, `tools` and
  `structured_output`;
- a model without `tools` is offered with `chat` only, and Flow Steward will not
  enable it (it needs all three);
- a model whose `/api/show` fails is still listed, with no metadata, and
  verification decides.

Model ids are kept exactly as Ollama returns them (`gpt-oss:20b`). The `digest`
is the model's revision: when it changes, Flow Steward marks the model's
verification stale.

Pages are at most 25 models, and a whole discovery has a 45-second budget.
Every page is a separate subprocess, so the cursor holds a fingerprint of the
tag list plus an offset. If the list changes between pages, discovery fails
with `invalid_response` and Flow Steward keeps the previous catalog. Run
**Discover models** again.

## Which models can work

Flow Steward routes work only to models that can chat, call tools and answer
in its structured format. The list of required capabilities is kept in one
place in Flow Steward (`REQUIRED_ROUTING_CAPABILITIES`) and checked live by
verification.

This extension reports a model's capabilities from Ollama's `/api/show`.
A model whose `capabilities` include `tools` is offered with chat, tools and
structured output (structured output rides on one forced tool call); a model
without `tools` is reported as chat only. When `/api/show` says nothing, the
model is reported with all three and verification decides.

Models the provider says lack a required capability are marked, for example
"Not supported: no tool calling", and hidden by default; **Show all models**
lists them too. What the provider reports is only a first filter.
Verification is the final authority: a hidden model can still be tried, and a
listed model can still fail.

## How models are verified

Flow Steward, not this extension, verifies a model before it can be enabled. It
runs a fixed probe: a plain chat, a forced tool call, a tool-result replay, and
two structured-output answers checked against a JSON Schema with exact
(`const`) values. A model that fails any step stays disabled and shows the
reason. A verification lasts 30 days.

## Ollama limits this extension works around

- **The hosted API ignores `format`.** Ollama's docs say:
  *"Ollama's Cloud currently does not support structured outputs."* So
  `llm.chat_structured` asks for the answer as **one forced tool call** whose
  parameters are the requested schema. It also sends `format`, which a local
  Ollama does enforce, and states the schema in the final instruction, because
  a model's prompt template can drop schema details. If the model answers in
  plain JSON content instead of a tool call, that JSON is used.
- **Some model templates drop `const`.** `const: x` is rewritten as the
  equivalent `enum: [x]` in tool parameters. A `const` beside an explicit
  `enum` is left alone so the schema is never loosened. Flow Steward still
  validates the answer against the original schema.
- **No `tool_choice` or `parallel_tool_calls`.** `tool_choice: none` withholds
  the tools. `required` and "one call at a time" are checked on the response:
  if the model ignores them, the call fails with `capability_mismatch`.
- **Free-tier refusals.** ollama.com answers `402` for models outside your
  plan ("not included in your free usage"). They are listed, but verifying or
  using them fails with `billing_quota_exceeded`. On the free plan,
  `gpt-oss:20b`, `gpt-oss:120b` and `gemma4:31b` passed verification; others
  (for example `glm-5.3-flash`, `deepseek-v4.1-flash`) were refused.
- **`/api/tags` is public on ollama.com,** so the model list alone proves
  nothing about the key. For ollama.com, **Discover models** first calls
  `POST /api/me` (no model runs) and stops with `authentication_error` when
  Ollama rejects the key. The usual cause is a partly copied key: a full
  Ollama key is two parts joined by a dot, and double-clicking selects only
  one part. Copy the whole key from
  [ollama.com/settings/keys](https://ollama.com/settings/keys).
- **A self-hosted Ollama is checked by its model list.** Since 1.2.5 a Base URL
  other than ollama.com is never sent to `POST /api/me`: a local Ollama answers
  401 there unless it is signed in to an ollama.com account, which it does not
  need to serve its own models. **Discover models** (and **Save connection**)
  pass when `GET /api/tags` answers. A 401/403 counts as a rejected key only
  when you entered a key or the server is ollama.com; otherwise it is reported
  as a failed request (`upstream_error`), for example a cloud model (`…-cloud`)
  on a local Ollama that is not signed in.
- **A prompt longer than the model's context window is refused, not cut.** A
  self-hosted Ollama chooses its default context length from the available VRAM
  (4k tokens under 24 GiB, 32k from 24 GiB, 256k from 48 GiB; see
  [Ollama's context-length guide](https://docs.ollama.com/context-length)) and,
  unless told otherwise, silently drops what does not fit. Since 1.2.6 chat
  requests to a self-hosted server send `truncate: false`, so an Ollama server
  that honours it refuses an oversized request and the step fails with a message
  naming the prompt and context sizes. A server that ignores `truncate: false`
  still truncates silently; update Ollama, or check with a long prompt. Raise the
  context on the server (`OLLAMA_CONTEXT_LENGTH`, or `num_ctx` in the model's
  Modelfile) or shorten the input. Structured answers add the JSON Schema to the
  prompt, so they need more room than a plain chat.
- **A model that is not loaded yet can miss the first verification.** A local
  Ollama loads a model on first use, which can take longer than Flow Steward's
  verification allows (`timeout`). Load it once (for example
  `ollama run <model> hi`, or keep it loaded with `OLLAMA_KEEP_ALIVE`) and
  **Try again**.
- **Verification can be flaky for some models.** Verification runs a real
  model, so its result can vary. `gpt-oss:120b` passed most runs but about one
  in five failed the tool-result step (`capability_mismatch`), because it
  summarised the tool call without repeating its result. **Reverify** repeats
  the check; the check itself is not relaxed.

## Self-hosted Ollama

An Ollama on a public HTTPS address works with no extra setup: put its URL in
**Base URL**, and an API key only if your server checks one.

An Ollama on your own machine or local network (`localhost`, `127.0.0.1`,
`192.168.x.x`, `10.x.x.x`, `172.16–31.x.x`, `fc00::/7`) is refused by default.
Saving such a URL is rejected with a message that gives the exact command for
your installation. A Flow Steward administrator allows it in one of two ways.

**Just this server (recommended, Flow Steward 0.9.23 or newer).** List the
server's exact origin, `scheme://host:port`, in the host setting
`FS_ALLOWED_PRIVATE_ORIGINS`:

```bash
flow-steward config set FS_ALLOWED_PRIVATE_ORIGINS=http://host.docker.internal:11434
flow-steward config apply
```

(On Compact, run `./flow-steward config set …` and `./flow-steward config apply`
from the installation folder.) Separate several servers with commas. The Base
URL must match the entry exactly: same scheme, same host name, same port. So
`http://host.docker.internal:11434` does not admit port 11435, `https://` on
the same port, or the same address written as an IP. Every other private
address stays refused, and so do MCP connectors and other outbound requests to
private hosts.

**Every private address.** `FS_ALLOW_PRIVATE_REMOTE_URLS=1` allows any private
or loopback address, for this extension and for other outbound connections of
the installation. Prefer the setting above.

Either way:

- private and loopback addresses may use `http://` or `https://`;
- public addresses still need `https://`;
- link-local addresses, including the cloud metadata service `169.254.169.254`
  and `fe80::/10`, are refused anyway, as are CGNAT, multicast, reserved and
  unspecified addresses, even when an allowed host name resolves to one.

The settings are the host's decision. Flow Steward passes them to the extension
as `runtime_context.network_policy.allow_private_addresses` and
`runtime_context.network_policy.allowed_private_origins`, and the extension never
reads host environment for them. An older Flow Steward does not send
`allowed_private_origins`; there only `FS_ALLOW_PRIVATE_REMOTE_URLS=1` works.

**`localhost` is the Flow Steward container, not your computer.** Flow Steward
(the Compact install in particular) runs in Docker, so `http://localhost:11434`
reaches the container itself, where no Ollama runs. To reach an Ollama on the
machine running Docker:

- Docker Desktop (macOS, Windows): use `http://host.docker.internal:11434`.
- Linux: add `extra_hosts: ["host.docker.internal:host-gateway"]` to the Flow
  Steward service, or use the host's LAN address, e.g. `http://192.168.1.20:11434`.
- Start Ollama so it listens beyond its own loopback: `OLLAMA_HOST=0.0.0.0 ollama serve`.

## Network safety

By default the base URL must be public HTTPS. `http://`, `localhost`,
`*.local`, URLs with credentials, and hosts that resolve to any loopback,
private, link-local, CGNAT, multicast or reserved address are refused,
including when only one of several DNS answers is unsafe. With private
addresses allowed, or for a base URL whose exact origin the administrator
listed, the rules above apply instead. Every name is resolved once
and each request is pinned to the address that was checked, so DNS cannot
rebind it elsewhere, and TLS still verifies the hostname. Redirects are never
followed, so the key cannot be forwarded elsewhere. Upstream bodies are capped
at 5 MiB.

## Errors

Every failure leaves the extension as one of these categories, never as
upstream text: `authentication_error`, `billing_quota_exceeded`,
`model_unavailable`, `rate_limited`, `timeout`, `capability_mismatch`,
`invalid_response`, `upstream_error`. Model discovery can be retried safely. A
failed chat is not retried automatically, because it may already have run
upstream.

## Files

| File | Purpose |
| --- | --- |
| `extension.yaml` | Manifest: subprocess entrypoint and the `llm_provider` contract |
| `main.py` | Subprocess entrypoint: reads the host request on stdin and dispatches `llm.list_models`, `llm.chat`, `llm.chat_structured` |
| `runtime.py` | Ollama HTTP client and the three operations |
| `health.py` | Health command run by the host |
| `fixtures/` | Canonical results of each operation; the tests compare against them |
| `ui/` | Extension page shown in Flow Steward |

### Host contract in one paragraph

The host runs `python3 main.py` with one JSON request on stdin. Its root
`contract_version` is `extension_host_v2` and `runtime_context` carries the
four execution-scope keys; anything else is refused before any work.
`mode` is `query` or `action`, the operation is in `query.query_id` /
`action.action_id`, and its arguments are in `query.params` / `action.input`. The
provider settings arrive as runtime resources:
`runtime_context.resources.connection_config` and
`runtime_context.resources.provider_secrets`. The extension prints
`{"ok": true, "result": …}` and exits 0. On failure it prints
`{"ok": false, "error_code", "error", "errors": [{"code", "message"}]}` and exits
2, which the host treats as a provider error rather than a crash.

## Development

```bash
python -m venv .venv && . .venv/bin/activate
pip install pytest==8.3.5 PyYAML==6.0.3 dev-wheels/flowsteward_extension_sdk-*.whl
python -m pytest -q                                    # every handler, with mocked HTTP
python .github/scripts/package_extension.py            # dist/flowsteward.ollama-remote-<version>.zip
python .github/scripts/catalog_check.py dist/*.zip     # what the catalog would say
```

These are the same steps CI runs. No test touches the network. Each test
replaces `runtime._request_json`, or the socket layer for the transport tests.
To validate the bundle with Flow Steward itself:

```bash
flow-steward extensions validate flowsteward.ollama-remote --root <directory containing this bundle>
```

Releases: bump `version` in `extension.yaml`, add a line to `CHANGELOG.md`, then
push a matching tag (`v1.1.1`). The release workflow publishes the archive CI
built.
