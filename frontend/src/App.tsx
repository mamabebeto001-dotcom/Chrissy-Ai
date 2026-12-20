import { FormEvent, useEffect, useState } from "react";
import { ArrowUp, Bot, FileUp, LogIn, LogOut, Plus, Sparkles, UserRound } from "lucide-react";

type Message = { role: "user" | "assistant"; content: string };
type User = { id: string; email: string };
type AuthResult = { access_token: string; user: User };
type Conversation = { id: string; title: string };
type ModelStatus = { private_mode: boolean; configured: boolean; reachable: boolean; trained?: boolean; runtime?: string; model: string | null; message: string };
const API = (import.meta.env.VITE_API_URL as string | undefined) ?? "http://127.0.0.1:8000/api/v1";
const STORAGE_KEY = "chrissy-ai-conversation-v1";
const TOKEN_KEY = "chrissy-ai-access-token";
const USER_KEY = "chrissy-ai-user";

async function request<T>(path: string, init: RequestInit = {}, token?: string): Promise<T> {
  const response = await fetch(API + path, {
    ...init,
    headers: { ...(init.body ? { "Content-Type": "application/json" } : {}), ...(token ? { Authorization: `Bearer ${token}` } : {}), ...init.headers },
  });
  if (!response.ok) {
    const data = await response.json().catch(() => null) as { detail?: string } | null;
    throw new Error(data?.detail || `Request failed (${response.status})`);
  }
  if (response.status === 204) return undefined as T;
  return response.json() as Promise<T>;
}

export default function App() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [token, setToken] = useState(() => localStorage.getItem(TOKEN_KEY) || "");
  const [user, setUser] = useState<User | null>(() => {
    try { const raw = localStorage.getItem(USER_KEY); return raw ? JSON.parse(raw) as User : null; } catch { return null; }
  });
  const [authOpen, setAuthOpen] = useState(false);
  const [authMode, setAuthMode] = useState<"login" | "register">("login");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [conversationId, setConversationId] = useState("");
  const [history, setHistory] = useState<Conversation[]>([]);
  const [uploading, setUploading] = useState(false);
  const [modelStatus, setModelStatus] = useState<ModelStatus | null>(null);
  const [knowledgeCount, setKnowledgeCount] = useState(0);
  const [generating, setGenerating] = useState(false);

  useEffect(() => {
    request<ModelStatus>("/models/status").then(setModelStatus).catch(() => setModelStatus(null));
    if (!token) {
      try { const saved = localStorage.getItem(STORAGE_KEY); if (saved) setMessages(JSON.parse(saved) as Message[]); } catch { localStorage.removeItem(STORAGE_KEY); }
      return;
    }
    request<User>("/auth/me", {}, token).then(setUser).catch(() => signOut());
    request<Conversation[]>("/conversations", {}, token).then(setHistory).catch(cause => setError(cause instanceof Error ? cause.message : "Could not load conversations."));
  }, []);

  useEffect(() => {
    if (!token) localStorage.setItem(STORAGE_KEY, JSON.stringify(messages));
  }, [messages, token]);

  function signOut() {
    localStorage.removeItem(TOKEN_KEY); localStorage.removeItem(USER_KEY);
    setToken(""); setUser(null); setHistory([]); setConversationId(""); setMessages([]);
    localStorage.removeItem(STORAGE_KEY); setError("");
  }

  async function authenticate(event: FormEvent<HTMLFormElement>) {
    event.preventDefault(); setBusy(true); setError("");
    try {
      const data = await request<AuthResult>(authMode === "login" ? "/auth/login" : "/auth/register", {
        method: "POST", body: JSON.stringify({ email, password }),
      });
      localStorage.setItem(TOKEN_KEY, data.access_token); localStorage.setItem(USER_KEY, JSON.stringify(data.user));
      setToken(data.access_token); setUser(data.user); setMessages([]); setConversationId("");
      setAuthOpen(false); setPassword("");
      const items = await request<Conversation[]>("/conversations", {}, data.access_token); setHistory(items);
    } catch (cause) { setError(cause instanceof Error ? cause.message : "Authentication failed."); }
    finally { setBusy(false); }
  }

  async function openConversation(id: string) {
    if (!token) return;
    setBusy(true); setError("");
    try {
      const data = await request<{ id: string; messages: Message[] }>(`/conversations/${id}`, {}, token);
      setConversationId(id); setMessages(data.messages);
    } catch (cause) { setError(cause instanceof Error ? cause.message : "Could not open conversation."); }
    finally { setBusy(false); }
  }

  async function generateProject() {
    if (generating) return;
    setGenerating(true); setError("");
    try {
      const response = await fetch(API + "/projects/generate-zip", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name: "Chrissy Fullstack App", template: "fullstack" }),
      });
      if (!response.ok) {
        const data = await response.json().catch(() => null) as { detail?: string } | null;
        throw new Error(data?.detail || "Project generation failed.");
      }
      const blob = await response.blob();
      const url = URL.createObjectURL(blob);
      const anchor = document.createElement("a");
      anchor.href = url; anchor.download = "chrissy-fullstack-app.zip";
      document.body.appendChild(anchor); anchor.click(); anchor.remove();
      URL.revokeObjectURL(url);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not generate project.");
    } finally { setGenerating(false); }
  }

  async function uploadFile(file?: File) {
    if (!file || uploading) return;
    setUploading(true); setError("");
    try {
      const form = new FormData(); form.append("file", file);
      const response = await fetch(API + "/files/extract-text", { method: "POST", body: form });
      const data = await response.json() as { text?: string; detail?: string; filename?: string };
      if (!response.ok) throw new Error(data.detail || `Upload failed (${response.status})`);
      const extracted = (data.text || "").slice(0, 24000);
      if (!extracted.trim()) throw new Error("No readable text was found in this file.");
      if (token) {
        const form = new FormData();
        form.append("file", file);
        const saved = await fetch(API + "/knowledge/documents", {
          method: "POST",
          headers: { Authorization: `Bearer ${token}` },
          body: form,
        });
        const savedData = await saved.json().catch(() => null) as { detail?: string | { message?: string } } | null;
        if (!saved.ok && saved.status !== 409) {
          const detail = typeof savedData?.detail === "string" ? savedData.detail : savedData?.detail?.message;
          throw new Error(detail || "Could not save this file to your private knowledge base.");
        }
        const documents = await request<Array<{ id: string }>>("/knowledge/documents", {}, token);
        setKnowledgeCount(documents.length);
      }
      setInput(current => (current ? current + "\n\n" : "") + `Please analyze this file: ${file.name}\n\n` + extracted);
    } catch (cause) { setError(cause instanceof Error ? cause.message : "Could not read this file."); }
    finally { setUploading(false); }
  }

  async function sendMessage() {
    const value = input.trim();
    if (!value || busy) return;
    const next: Message[] = [...messages, { role: "user", content: value }];
    setMessages(next); setInput(""); setError(""); setBusy(true);
    try {
      let activeId = conversationId;
      if (token && !activeId) {
        const created = await request<Conversation>("/conversations", { method: "POST", body: JSON.stringify({ title: value.slice(0, 70) }) }, token);
        activeId = created.id; setConversationId(activeId); setHistory(items => [created, ...items]);
      }
      if (token && activeId) await request("/conversations/" + activeId + "/messages", { method: "POST", body: JSON.stringify({ role: "user", content: value }) }, token);
      const response = await fetch(API + "/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json", ...(token ? { Authorization: "Bearer " + token } : {}) },
        body: JSON.stringify({ messages: next, language: "auto", ...(token && activeId ? { conversation_id: activeId } : {}) }),
      });
      if (!response.ok) {
        const detail = await response.json().catch(() => null) as { detail?: string } | null;
        throw new Error(detail?.detail || `Request failed (${response.status})`);
      }
      const data = await response.json() as { message: string };
      if (typeof data.message !== "string") throw new Error("Invalid response from Chrissy API.");
      setMessages([...next, { role: "assistant", content: data.message }]);
      if (token && activeId) await request("/conversations/" + activeId + "/messages", { method: "POST", body: JSON.stringify({ role: "assistant", content: data.message }) }, token);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Chrissy API ntibashije gusubiza. Ongera ugerageze.");
    } finally { setBusy(false); }
  }

  function newChat() { setMessages([]); setInput(""); setError(""); setConversationId(""); if (!token) localStorage.removeItem(STORAGE_KEY); }
  function handleSubmit(event: FormEvent<HTMLFormElement>) { event.preventDefault(); void sendMessage(); }

  return <main className="shell">
    <aside className="sidebar">
      <div className="brand"><span className="brand-mark"><Sparkles /></span>chrissy<span className="brand-ai">.ai</span></div>
      <button className="new-chat" onClick={newChat}><Plus size={17} /> New chat</button>
      <button className="new-chat" onClick={() => void generateProject()} disabled={generating}><FileUp size={17} /> {generating ? "Building ZIP…" : "Generate full-stack ZIP"}</button>
      <p className="side-label">YOUR WORKSPACE</p>
      <div className="history-list">{history.map(item => <button key={item.id} className={conversationId === item.id ? "history-item active" : "history-item"} onClick={() => void openConversation(item.id)}>{item.title}</button>)}</div>
      <p className="side-note">{token ? `Your chats are synced. Private knowledge files: ${knowledgeCount}.` : "Sign in to sync conversations and build your private knowledge base."}</p>
      <div className="sidebar-bottom"><div className="avatar">C</div><div className="account-info"><strong>{user?.email || "Chrissy AI"}</strong><small>{user ? "Personal account" : "Guest workspace"}</small></div>
        {user ? <button className="icon-button" onClick={signOut} title="Sign out" aria-label="Sign out"><LogOut size={17}/></button> : <button className="icon-button" onClick={() => {setAuthMode("login");setAuthOpen(true);}} title="Sign in" aria-label="Sign in"><LogIn size={17}/></button>}
      </div>
    </aside>
    <section className="main">
      <header><span className="status-dot" /> Chrissy AI <span className="model-tag">{modelStatus?.private_mode ? "Private AI" : "AI workspace"}</span><span className="model-health" title={modelStatus?.message || "Checking native ChrissyGPT status"}>{modelStatus?.trained ? `● ${modelStatus.model}` : "ChrissyGPT not trained"}</span><button className="header-account" onClick={() => {setAuthMode("login");setAuthOpen(true);}}>{user ? <><UserRound size={15}/> Account</> : "Sign in / Create account"}</button></header>
      {!modelStatus?.trained && <div className="training-notice" role="status"><strong>Training in progress</strong><span>ChrissyGPT has not been trained and installed yet. Chat is currently in transparent demo mode; no third-party model is used.</span></div>}
      <div className="conversation">
        {!messages.length ? <div className="welcome"><div className="hero-icon"><Bot size={34} /></div><p className="eyebrow">YOUR INTELLIGENT WORKSPACE</p><h1>Muraho. I’m <span>Chrissy.</span></h1><p className="subhead">Think, create, learn, and build — all in one place.</p><div className="suggestions">
          <button onClick={() => setInput("Help me build a full-stack application.")}>Build a full-stack project</button><button onClick={() => setInput("Explain this topic in Kinyarwanda and English.")}>Learn in my language</button><button onClick={() => setInput("Help me plan and organize my work.")}>Plan a project</button>
        </div></div> : <div className="messages">{messages.map((message, index) => <article className={message.role} key={index}><div className="message-avatar">{message.role === "assistant" ? <Sparkles size={16} /> : "Y"}</div><div><b>{message.role === "assistant" ? "Chrissy" : "You"}</b><p>{message.content}</p></div></article>)}{busy && <p className="typing">Chrissy is thinking…</p>}</div>}
        {error && <p className="error" role="alert">{error}</p>}
      </div>
      <div className="composer-wrap"><form className="composer" onSubmit={handleSubmit}><label className="upload-button" title="Attach a document"><FileUp size={18}/><input type="file" accept=".txt,.md,.csv,.json,.py,.js,.ts,.tsx,.jsx,.html,.css,.yaml,.yml,.xml,.pdf,.docx,.xlsx" onChange={event => { void uploadFile(event.target.files?.[0]); event.currentTarget.value = ""; }} /></label><textarea value={input} onChange={event => setInput(event.target.value)} onKeyDown={event => { if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); void sendMessage(); } }} placeholder="Message Chrissy…" rows={1} aria-label="Message Chrissy" /><button disabled={!input.trim() || busy} aria-label="Send"><ArrowUp /></button></form><p className="disclaimer">{uploading ? "Reading your document…" : "Attach TXT, PDF, DOCX or XLSX files. Chrissy can make mistakes; verify important information."}</p></div>
    </section>
    {authOpen && <div className="modal-backdrop" onClick={() => setAuthOpen(false)}><section className="auth-modal" onClick={event => event.stopPropagation()}><button className="modal-close" onClick={() => setAuthOpen(false)}>×</button><div className="hero-icon"><UserRound/></div><h2>{authMode === "login" ? "Welcome back" : "Create your account"}</h2><p>Save your conversations and access them on your devices.</p><form onSubmit={authenticate}><label>Email<input type="email" required autoComplete="email" value={email} onChange={e => setEmail(e.target.value)} placeholder="you@example.com"/></label><label>Password<input type="password" required minLength={authMode === "register" ? 8 : 1} autoComplete={authMode === "login" ? "current-password" : "new-password"} value={password} onChange={e => setPassword(e.target.value)} placeholder="At least 8 characters"/></label><button className="auth-submit" disabled={busy}>{busy ? "Please wait…" : authMode === "login" ? "Sign in" : "Create account"}</button></form><button className="auth-switch" onClick={() => setAuthMode(authMode === "login" ? "register" : "login")}>{authMode === "login" ? "New to Chrissy? Create an account" : "Already registered? Sign in"}</button></section></div>}
  </main>;
}
