import { ReactNode, useEffect, useState } from "react";
import { AUTH_EVENT, clearSession, getSession, initializeSession, Session, signIn, signOut } from "./auth";

export function AuthGate({ children }: { children: ReactNode }) {
  const [session, setSession] = useState<Session | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;
    const update = () => { if (active) setSession(getSession()); };
    window.addEventListener(AUTH_EVENT, update);
    initializeSession().then(update).catch((err) => {
      if (active) setError(err instanceof Error ? err.message : "Unable to sign in.");
    }).finally(() => { if (active) setLoading(false); });
    return () => { active = false; window.removeEventListener(AUTH_EVENT, update); };
  }, []);

  useEffect(() => {
    if (!session) return;
    const timer = window.setTimeout(() => clearSession(session.accessToken), Math.max(0, session.expiresAt - Date.now()));
    return () => window.clearTimeout(timer);
  }, [session]);

  async function login() {
    setError("");
    try { await signIn(); } catch (err) { setError(err instanceof Error ? err.message : "Unable to sign in."); }
  }

  if (loading) return <main className="shell"><p role="status">Checking your session…</p></main>;
  if (!session) return (
    <main className="shell">
      <header className="header"><h1 className="title">KnowledgePilot</h1><p className="subtitle">Your documents, private to you.</p></header>
      <section className="panel login-panel">
        <h2>Sign in to your workspace</h2>
        <p>Upload documents and ask questions in your private workspace.</p>
        {error && <p className="banner-error" role="alert">{error}</p>}
        <button className="send" onClick={() => void login()}>Sign in</button>
      </section>
    </main>
  );
  return (
    <div key={session.accessToken}>
      <div className="account-bar"><span>Private workspace</span><button className="btn-secondary" onClick={() => {
        try { signOut(); } catch { clearSession(); }
      }}>Sign out</button></div>
      {children}
    </div>
  );
}
