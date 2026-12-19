import { FormEvent, useEffect, useState } from "react";
import { ArrowUp, Bot, Plus, Sparkles } from "lucide-react";

type Message = { role: "user" | "assistant"; content: string };
const API = (import.meta.env.VITE_API_URL as string | undefined) ?? "http://127.0.0.1:8000/api/v1";
const STORAGE_KEY = "chrissy-ai-conversation-v1";

export default function App() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    try {
      const saved = localStorage.getItem(STORAGE_KEY);
      if (saved) {
        const parsed: unknown = JSON.parse(saved);
        if (Array.isArray(parsed)) setMessages(parsed.filter((item): item is Message =>
          item && (item.role === "user" || item.role === "assistant") && typeof item.content === "string"
        ));
      }
    } catch {
      localStorage.removeItem(STORAGE_KEY);
    }
  }, []);

  useEffect(() => {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(messages));
  }, [messages]);

  async function sendMessage() {
    const value = input.trim();
    if (!value || busy) return;
    const next: Message[] = [...messages, { role: "user", content: value }];
    setMessages(next);
    setInput("");
    setError("");
    setBusy(true);
    try {
      const response = await fetch(API + "/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ messages: next, language: "auto" }),
      });
      if (!response.ok) {
        const detail = await response.json().catch(() => null) as { detail?: string } | null;
        throw new Error(detail?.detail || `Request failed (${response.status})`);
      }
      const data = await response.json() as { message: string };
      if (typeof data.message !== "string") throw new Error("Invalid response from Chrissy API.");
      setMessages([...next, { role: "assistant", content: data.message }]);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Chrissy API ntibashije gusubiza. Ongera ugerageze.");
    } finally {
      setBusy(false);
    }
  }

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    void sendMessage();
  }

  function newChat() {
    setMessages([]);
    setInput("");
    setError("");
    localStorage.removeItem(STORAGE_KEY);
  }

  return <main className="shell">
    <aside className="sidebar">
      <div className="brand"><span className="brand-mark"><Sparkles /></span>chrissy<span className="brand-ai">.ai</span></div>
      <button className="new-chat" onClick={newChat}><Plus size={17} /> New chat</button>
      <p className="side-label">YOUR WORKSPACE</p>
      <p className="side-note">{messages.length ? "Current conversation is saved on this device." : "Your conversations will appear here."}</p>
      <div className="sidebar-bottom"><div className="avatar">C</div><div><strong>Chrissy AI</strong><small>Personal workspace</small></div></div>
    </aside>
    <section className="main">
      <header><span className="status-dot" /> Chrissy AI <span className="model-tag">AI workspace</span></header>
      <div className="conversation">
        {!messages.length ? <div className="welcome">
          <div className="hero-icon"><Bot size={34} /></div>
          <p className="eyebrow">YOUR INTELLIGENT WORKSPACE</p>
          <h1>Muraho. I’m <span>Chrissy.</span></h1>
          <p className="subhead">Think, create, learn, and build — all in one place.</p>
          <div className="suggestions">
            <button onClick={() => setInput("Help me build a full-stack application.")}>Build a full-stack project</button>
            <button onClick={() => setInput("Explain this topic in Kinyarwanda and English.")}>Learn in my language</button>
            <button onClick={() => setInput("Help me plan and organize my work.")}>Plan a project</button>
          </div>
        </div> : <div className="messages">
          {messages.map((message, index) => <article className={message.role} key={index}>
            <div className="message-avatar">{message.role === "assistant" ? <Sparkles size={16} /> : "Y"}</div>
            <div><b>{message.role === "assistant" ? "Chrissy" : "You"}</b><p>{message.content}</p></div>
          </article>)}
          {busy && <p className="typing">Chrissy is thinking…</p>}
        </div>}
        {error && <p className="error" role="alert">{error}</p>}
      </div>
      <div className="composer-wrap">
        <form className="composer" onSubmit={handleSubmit}>
          <textarea value={input} onChange={event => setInput(event.target.value)}
            onKeyDown={event => { if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); void sendMessage(); } }}
            placeholder="Message Chrissy…" rows={1} aria-label="Message Chrissy" />
          <button disabled={!input.trim() || busy} aria-label="Send"><ArrowUp /></button>
        </form>
        <p className="disclaimer">Chrissy AI can make mistakes. Verify important information.</p>
      </div>
    </section>
  </main>;
}
