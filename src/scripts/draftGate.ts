/**
 * Wires up the `/drafts` sign-in panel and the Publish buttons.
 *
 * Markup contract (see DraftGate.astro and PublishDraft.astro):
 *   [data-draft-root]      wrapper carrying the allowed login
 *   [data-draft-loading]   shown while the token is being checked
 *   [data-draft-gate]      the sign-in form
 *   [data-draft-content]   the thing being gated
 *   [data-draft-publish]   a Publish button, carrying repo/branch/path/title
 */

import {
  CREATE_TOKEN_URL,
  clearAuth,
  getToken,
  readSession,
  setToken,
  verifyToken,
  writeSession,
} from "./githubAuth";
import { publishDraft } from "./draftPublish";

type Strings = Record<string, string>;

const fill = (template: string, vars: Record<string, string>) =>
  template.replace(/\{\{(\w+)\}\}/g, (_, key: string) => vars[key] ?? "");

function readStrings(root: HTMLElement): Strings {
  const node = root.querySelector("[data-draft-strings]");
  try {
    return JSON.parse(node?.textContent ?? "{}") as Strings;
  } catch {
    return {};
  }
}

function initGate(root: HTMLElement) {
  const allowedUser = root.dataset.draftUser ?? "";
  const t = readStrings(root);

  const loading = root.querySelector<HTMLElement>("[data-draft-loading]");
  const gate = root.querySelector<HTMLElement>("[data-draft-gate]");
  const content = root.querySelector<HTMLElement>("[data-draft-content]");
  const form = root.querySelector<HTMLFormElement>("[data-draft-form]");
  const input = root.querySelector<HTMLInputElement>("[data-draft-token]");
  const error = root.querySelector<HTMLElement>("[data-draft-error]");
  const identity = root.querySelector<HTMLElement>("[data-draft-identity]");
  const submit = root.querySelector<HTMLButtonElement>("[data-draft-submit]");

  if (!gate || !content) return;

  const show = (element: HTMLElement | null, visible: boolean) => {
    if (element) element.hidden = !visible;
  };

  const setError = (message: string) => {
    if (!error) return;
    error.textContent = message;
    error.hidden = message === "";
  };

  function unlock(login: string) {
    show(loading, false);
    show(gate, false);
    show(content, true);
    if (identity) {
      identity.textContent = fill(t.signedInAs ?? "Signed in as {{login}}", {
        login,
      });
    }
    document.documentElement.dataset.draftAuth = "in";
    // Other pages read this to decide whether to show the Drafts nav link.
    window.dispatchEvent(new CustomEvent("drafts:authchange"));
  }

  function lock(message = "") {
    show(loading, false);
    show(content, false);
    show(gate, true);
    setError(message);
    delete document.documentElement.dataset.draftAuth;
    window.dispatchEvent(new CustomEvent("drafts:authchange"));
  }

  async function check(token: string, { quiet = false } = {}) {
    const result = await verifyToken(token);

    if (!result.ok) {
      // A rejected token is worth forgetting; a flaky network is not.
      if (result.reason.includes("rejected")) clearAuth();
      if (!quiet) lock(result.reason);
      return;
    }
    if (result.login !== allowedUser) {
      clearAuth();
      lock(
        fill(t.errorWrongAccount ?? "{{login}} can't read these drafts.", {
          login: result.login,
        })
      );
      return;
    }

    writeSession(result.login);
    unlock(result.login);
  }

  form?.addEventListener("submit", event => {
    event.preventDefault();
    const token = input?.value.trim() ?? "";
    if (!token) {
      setError(t.errorEmpty ?? "Paste a token first.");
      return;
    }

    setError("");
    if (submit) {
      submit.disabled = true;
      submit.textContent = t.signingIn ?? "Checking...";
    }

    void verifyToken(token).then(result => {
      if (submit) {
        submit.disabled = false;
        submit.textContent = t.signIn ?? "Sign in";
      }
      if (!result.ok) {
        setError(result.reason);
        return;
      }
      if (result.login !== allowedUser) {
        setError(
          fill(t.errorWrongAccount ?? "{{login}} can't read these drafts.", {
            login: result.login,
          })
        );
        return;
      }
      setToken(token);
      writeSession(result.login);
      if (input) input.value = "";
      unlock(result.login);
    });
  });

  root
    .querySelector<HTMLElement>("[data-draft-signout]")
    ?.addEventListener("click", () => {
      clearAuth();
      lock();
    });

  const createLink = root.querySelector<HTMLAnchorElement>(
    "[data-draft-create-token]"
  );
  if (createLink) createLink.href = CREATE_TOKEN_URL;

  // --- decide what to render -------------------------------------------------
  const token = getToken();
  if (!token) {
    lock();
    return;
  }

  const session = readSession();
  if (session?.login === allowedUser) {
    // Trusted from the last check: reveal now, confirm in the background so a
    // revoked token still takes effect without a visible delay on every page.
    unlock(session.login);
    void check(token, { quiet: true });
    return;
  }

  show(loading, true);
  show(gate, false);
  show(content, false);
  void check(token);
}

function initPublishButtons(root: HTMLElement) {
  const t = readStrings(root);

  for (const button of root.querySelectorAll<HTMLButtonElement>(
    "[data-draft-publish]"
  )) {
    if (button.dataset.bound === "true") continue;
    button.dataset.bound = "true";

    const status = button.parentElement?.querySelector<HTMLElement>(
      "[data-draft-publish-status]"
    );
    const {
      repo = "",
      branch = "main",
      path = "",
      title = "",
    } = button.dataset;

    const say = (message: string, kind: "ok" | "error" | "busy") => {
      if (!status) return;
      status.textContent = message;
      status.hidden = message === "";
      status.dataset.state = kind;
    };

    button.addEventListener("click", () => {
      const token = getToken();
      if (!token) {
        say("Sign in again to publish.", "error");
        return;
      }
      const confirmText = fill(
        t.publishConfirm ?? "Publish “{{title}}” to the live site?",
        { title }
      );
      if (!window.confirm(confirmText)) return;

      button.disabled = true;
      say(t.publishing ?? "Publishing...", "busy");

      void publishDraft({ token, repo, branch, path, title })
        .then(() => {
          say(t.published ?? "Published.", "ok");
          button.hidden = true;
        })
        .catch((cause: unknown) => {
          button.disabled = false;
          say(
            fill(t.publishFailed ?? "Could not publish: {{error}}", {
              error: cause instanceof Error ? cause.message : String(cause),
            }),
            "error"
          );
        });
    });
  }
}

function init() {
  const root = document.querySelector<HTMLElement>("[data-draft-root]");
  if (!root) return;

  // Guards against wiring the same element twice when both the immediate call
  // and astro:page-load land. A view transition swaps in a fresh element, so
  // navigating between drafts still re-initialises.
  if (root.dataset.draftInit === "true") return;
  root.dataset.draftInit = "true";

  initPublishButtons(root);
  initGate(root);
}

// Called immediately as well as on page-load: if this module ever finishes
// executing after astro:page-load has fired, a listener alone would leave the
// content hidden with no way to sign in.
init();
document.addEventListener("astro:page-load", init);
