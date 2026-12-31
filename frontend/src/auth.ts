// Cognito public-client authorization code flow with PKCE. No client secret.
const SESSION_KEY = "knowledgepilot.session";
const LOGIN_KEY = "knowledgepilot.login";
export const AUTH_EVENT = "knowledgepilot-auth-change";
export type Session = { accessToken: string; expiresAt: number };

function configuration() {
  const rawDomain = import.meta.env.VITE_COGNITO_DOMAIN;
  const clientId = import.meta.env.VITE_COGNITO_CLIENT_ID;
  if (!rawDomain || !clientId) throw new Error("Sign-in is not configured. Please contact the site owner.");
  const domain = new URL(rawDomain);
  if (domain.protocol !== "https:" || domain.pathname !== "/" || domain.search || domain.hash) {
    throw new Error("Invalid sign-in configuration.");
  }
  return { domain: domain.origin, clientId: String(clientId), redirectUri: window.location.origin + "/" };
}

export function getSession(): Session | null {
  try {
    const value = JSON.parse(sessionStorage.getItem(SESSION_KEY) || "null");
    if (value && typeof value.accessToken === "string" && Number.isFinite(value.expiresAt) && value.expiresAt > Date.now()) {
      return value;
    }
  } catch { /* corrupted session is treated as signed out */ }
  sessionStorage.removeItem(SESSION_KEY);
  return null;
}

export function clearSession(expectedToken?: string) {
  if (expectedToken) {
    // Compare identity without getSession(), which discards expired tokens.
    // The expiry timer must still notify the UI to unmount private content.
    try {
      const stored = JSON.parse(sessionStorage.getItem(SESSION_KEY) || "null");
      if (stored && stored.accessToken !== expectedToken) return;
    } catch { /* clear corrupted session too */ }
  }
  sessionStorage.removeItem(SESSION_KEY);
  window.dispatchEvent(new Event(AUTH_EVENT));
}

function base64url(bytes: Uint8Array): string {
  return btoa(String.fromCharCode(...bytes)).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

export async function signIn(): Promise<void> {
  const config = configuration();
  const verifier = base64url(crypto.getRandomValues(new Uint8Array(32)));
  const state = base64url(crypto.getRandomValues(new Uint8Array(32)));
  const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(verifier));
  sessionStorage.setItem(LOGIN_KEY, JSON.stringify({ verifier, state, startedAt: Date.now() }));
  const url = new URL(config.domain + "/oauth2/authorize");
  url.search = new URLSearchParams({
    response_type: "code", client_id: config.clientId, redirect_uri: config.redirectUri,
    scope: "openid", state, code_challenge: base64url(new Uint8Array(digest)), code_challenge_method: "S256",
  }).toString();
  window.location.assign(url);
}

// Share the exchange promise across React StrictMode's repeated effect setup.
let initialization: Promise<Session | null> | undefined;
export function initializeSession(): Promise<Session | null> {
  return initialization ||= finishSignIn();
}

async function finishSignIn(): Promise<Session | null> {
  const params = new URLSearchParams(window.location.search);
  if (!params.has("code") && !params.has("error")) return getSession();
  const pending = sessionStorage.getItem(LOGIN_KEY);
  sessionStorage.removeItem(LOGIN_KEY);
  history.replaceState(null, "", window.location.pathname);
  clearSession();
  const login = pending ? JSON.parse(pending) : null;
  if (!login || login.state !== params.get("state") || typeof login.verifier !== "string" ||
      !Number.isFinite(login.startedAt) || Date.now() - login.startedAt > 10 * 60 * 1000) {
    throw new Error("Sign-in expired or could not be verified. Please try again.");
  }
  if (params.has("error")) throw new Error("Sign-in was cancelled or declined. Please try again.");
  const config = configuration();
  const response = await fetch(config.domain + "/oauth2/token", {
    method: "POST", headers: { "Content-Type": "application/x-www-form-urlencoded" },
    body: new URLSearchParams({ grant_type: "authorization_code", client_id: config.clientId,
      code: params.get("code")!, code_verifier: login.verifier, redirect_uri: config.redirectUri }),
  });
  if (!response.ok) throw new Error("Unable to finish sign-in. Please try again.");
  const tokens = await response.json();
  if (typeof tokens.access_token !== "string" || tokens.token_type?.toLowerCase() !== "bearer" ||
      !Number.isFinite(tokens.expires_in) || tokens.expires_in <= 30) {
    throw new Error("Invalid sign-in response.");
  }
  const session: Session = { accessToken: tokens.access_token, expiresAt: Date.now() + (tokens.expires_in - 30) * 1000 };
  // Per-tab session only; refresh and ID tokens are never persisted.
  sessionStorage.setItem(SESSION_KEY, JSON.stringify(session));
  window.dispatchEvent(new Event(AUTH_EVENT));
  return session;
}

export function signOut(): void {
  clearSession();
  sessionStorage.removeItem(LOGIN_KEY);
  const config = configuration();
  const url = new URL(config.domain + "/logout");
  url.search = new URLSearchParams({ client_id: config.clientId, logout_uri: config.redirectUri }).toString();
  window.location.assign(url);
}

export async function apiFetch(url: string, init?: RequestInit): Promise<Response> {
  const session = getSession();
  if (!session) {
    clearSession();
    throw new Error("Your session expired. Please sign in again.");
  }
  const headers = new Headers(init?.headers);
  headers.set("Authorization", `Bearer ${session.accessToken}`);
  const response = await fetch(url, { ...init, headers, cache: "no-store" });
  if (response.status === 401) {
    clearSession(session.accessToken);
    throw new Error("Your session expired. Please sign in again.");
  }
  return response;
}
