# Changelog

## 1.2.6

### Fixed

- A prompt that does not fit the model's context window is no longer cut off silently.
  A self-hosted Ollama drops the part of the prompt that does not fit (4096 tokens by
  default) and still answers, so an agent could finish without ever seeing its main
  instruction, most often when a structured answer adds the JSON Schema to the prompt.
  Chat requests to a self-hosted server now send `truncate: false`; Ollama then refuses
  the request with a 400 that names the prompt and context sizes, and the extension
  reports it as a failed, non-retryable request whose message states both sizes and how
  to raise the context length (`OLLAMA_CONTEXT_LENGTH`, or `num_ctx` in the model's
  Modelfile). A prompt of exactly the context size is refused as well. The failure also
  carries both counts as `context_overflow`, which a Flow Steward release that carries the matching
  fix shows in the step error; an older host reports the generic `upstream_error` and may
  retry.
  Requests to ollama.com are unchanged. Whether an older Ollama honours
  `truncate` on `/api/chat` is not verified; one that ignores it behaves as before.

## 1.2.5

### Fixed

- A self-hosted Ollama is no longer asked for an ollama.com account. **Save connection**
  and **Discover models** called `POST /api/me` for every Base URL; a local Ollama that
  is not signed in to ollama.com answers 401 there, and the check failed with "the
  provider rejected the API key" although no key was entered. The key check now runs
  only for ollama.com; a self-hosted server passes when its model list (`GET /api/tags`)
  answers.
- A 401/403 is reported as a rejected key only when a key was sent or the server is
  ollama.com. Without a key, a self-hosted server's refusal (for example a cloud model on
  a local Ollama that is not signed in) is reported as a failed request.

### Added

- Works with Flow Steward's `FS_ALLOWED_PRIVATE_ORIGINS` (0.9.23): an administrator can
  allow just one local server, for example `http://host.docker.internal:11434`, instead
  of every private address with `FS_ALLOW_PRIVATE_REMOTE_URLS=1`. The extension accepts
  a private Base URL only when its exact origin (scheme, host, port) is in the host's
  `network_policy.allowed_private_origins`; link-local and metadata addresses stay
  refused, redirects are still not followed, and the connection stays pinned to the
  checked address.

## 1.2.4

### Added

- Added a Support tab with links for reporting a problem, asking a question or requesting a feature in this extension's GitHub repository, and what to include in a report.

## 1.2.3

- Expand catalog and platform descriptions with capabilities and setup guidance.
- Update the CI pytest pin to 9.0.3.

## 1.2.2

- Use the original official provider artwork in the catalog and extension icon. Runtime behavior is unchanged.

## 1.2.1

- The logo (`icon.png`) now has a transparent background; in 1.2.0 the Flow Steward wave sat on a black box on dark themes.

## 1.2.0

- Logo: `icon.png`, the Flow Steward wave mark.
- Speaks the final extension host contract `extension_host_v2`
  (`runtime.contract_version`) and is built on `flowsteward-extension-sdk` 0.4.0.
  A request of another contract, with a missing execution-scope key
  (`group_id`, `for_each_id`, `step_id`, `step_execution_id`), with both a Group
  and a For each as its owner, or with a step but no step execution, is refused
  with `invalid_host_envelope` before Ollama is called. An older Flow Steward
  does not run this release.
- Works the same for a step at the root, in a Group or in a For each, and for
  calls outside a workflow (provider settings, model discovery).

## 1.1.2

- Explains its settings in Flow Steward: help text under Base URL and API key
  (`connection_config_help`, `provider_secret_help`). Needs extension host
  contract 1.3.0 (`platform_min: 1.3.0`).
- Accepts a Base URL pasted with an Ollama API path (`/api`, `/api/chat`,
  `/api/tags`, `/api/show`, `/api/generate`, `/v1`, `/v1/chat/completions`):
  the path is stripped and the server address is used.
- Checks the API key before listing models: **Discover models** fails with
  "authentication failed" when Ollama rejects the key (for example, only the
  part before the dot was copied), instead of loading the public model list and
  failing every model at verification. Uses `POST /api/me`, which runs no model;
  a self-hosted server without that endpoint is not affected.
- README: "Which Base URL to enter", with the right value for each setup and
  the endpoint addresses that are not a Base URL.

## 1.1.1

- Declares the default Base URL, `https://ollama.com`, as
  `connection_config_defaults`. Flow Steward compares effective settings, so
  emptying the Base URL while it holds the default (or saving the same value
  again) no longer makes verified models stale.
- Needs extension host contract 1.2.0 (`platform_min: 1.2.0`), the first that
  reads `connection_config_defaults`.

## 1.1.0

- Runs as an ordinary Flow Steward extension subprocess and asks only for
  Ollama's own settings: an optional API key and an optional Base URL.
- Needs extension host contract 1.1.0.
