import React from "react";
import ReactDOM from "react-dom/client";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import rehypeRaw from "rehype-raw";
import {
  CheckCircle2,
  Clock3,
  Download,
  Eye,
  FileText,
  Loader2,
  Plus,
  RefreshCw,
  Upload,
  XCircle,
} from "lucide-react";
import "./styles.css";

const API_BASE = import.meta.env.VITE_API_BASE ?? "http://localhost:9000";

type Status = "queued" | "processing" | "completed" | "failed" | "partial";

type BatchSummary = {
  id: number;
  name: string;
  status: Status;
  total: number;
  completed: number;
  failed: number;
  created_at: string;
  updated_at: string;
};

type DocumentItem = {
  id: number;
  batch_id: number;
  filename: string;
  mime_type: string;
  status: Status;
  markdown: string;
  error: string | null;
  created_at: string;
  updated_at: string;
};

type BatchDetail = BatchSummary & {
  documents: DocumentItem[];
};

function statusLabel(status: Status) {
  const labels: Record<Status, string> = {
    queued: "Queued",
    processing: "Processing",
    completed: "Completed",
    failed: "Failed",
    partial: "Partial",
  };
  return labels[status];
}

function StatusPill({ status }: { status: Status }) {
  const Icon = status === "completed" ? CheckCircle2 : status === "failed" ? XCircle : status === "processing" ? Loader2 : Clock3;
  return (
    <span className={`status ${status}`}>
      <Icon size={14} className={status === "processing" ? "spin" : ""} />
      {statusLabel(status)}
    </span>
  );
}

function formatDate(value: string) {
  return new Intl.DateTimeFormat("vi-VN", {
    dateStyle: "medium",
    timeStyle: "short",
  }).format(new Date(value));
}

function App() {
  const [batches, setBatches] = React.useState<BatchSummary[]>([]);
  const [selectedBatchId, setSelectedBatchId] = React.useState<number | null>(null);
  const [batch, setBatch] = React.useState<BatchDetail | null>(null);
  const [selectedDocumentId, setSelectedDocumentId] = React.useState<number | null>(null);
  const [tab, setTab] = React.useState<"markdown" | "preview">("preview");
  const [runName, setRunName] = React.useState("");
  const [files, setFiles] = React.useState<File[]>([]);
  const [uploading, setUploading] = React.useState(false);
  const [error, setError] = React.useState<string | null>(null);

  const selectedDocument = batch?.documents.find((doc) => doc.id === selectedDocumentId) ?? batch?.documents[0] ?? null;

  const loadBatches = React.useCallback(async () => {
    const response = await fetch(`${API_BASE}/api/batches`);
    if (!response.ok) throw new Error("Cannot load OCR runs");
    const data = (await response.json()) as BatchSummary[];
    setBatches(data);
    if (!selectedBatchId && data.length) setSelectedBatchId(data[0].id);
  }, [selectedBatchId]);

  const loadBatch = React.useCallback(async (batchId: number) => {
    const response = await fetch(`${API_BASE}/api/batches/${batchId}`);
    if (!response.ok) throw new Error("Cannot load OCR run");
    const data = (await response.json()) as BatchDetail;
    setBatch(data);
    setSelectedDocumentId((current) => {
      if (current && data.documents.some((doc) => doc.id === current)) return current;
      return data.documents[0]?.id ?? null;
    });
  }, []);

  React.useEffect(() => {
    loadBatches().catch((err) => setError(err.message));
  }, [loadBatches]);

  React.useEffect(() => {
    if (!selectedBatchId) return;
    loadBatch(selectedBatchId).catch((err) => setError(err.message));
  }, [selectedBatchId, loadBatch]);

  React.useEffect(() => {
    const active = batch?.status === "queued" || batch?.status === "processing";
    if (!active || !selectedBatchId) return;
    const timer = window.setInterval(() => {
      loadBatches().catch(() => undefined);
      loadBatch(selectedBatchId).catch(() => undefined);
    }, 2500);
    return () => window.clearInterval(timer);
  }, [batch?.status, selectedBatchId, loadBatch, loadBatches]);

  async function submitUpload(event: React.FormEvent) {
    event.preventDefault();
    if (!files.length) return;
    setUploading(true);
    setError(null);
    const formData = new FormData();
    formData.append("name", runName || `OCR ${new Date().toLocaleString("vi-VN")}`);
    files.forEach((file) => formData.append("files", file));

    try {
      const response = await fetch(`${API_BASE}/api/batches`, {
        method: "POST",
        body: formData,
      });
      if (!response.ok) {
        const payload = await response.json().catch(() => ({}));
        throw new Error(payload.detail ?? "Upload failed");
      }
      const created = (await response.json()) as BatchDetail;
      setRunName("");
      setFiles([]);
      setSelectedBatchId(created.id);
      setBatch(created);
      await loadBatches();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Upload failed");
    } finally {
      setUploading(false);
    }
  }

  function onFileChange(event: React.ChangeEvent<HTMLInputElement>) {
    setFiles(Array.from(event.target.files ?? []));
  }

  return (
    <main className="app">
      <aside className="sidebar">
        <div className="brand">
          <div className="brandIcon">
            <FileText size={22} />
          </div>
          <div>
            <h1>OCR Markdown</h1>
            <p>Unlimited-OCR document conversion</p>
          </div>
        </div>

        <form className="uploadPanel" onSubmit={submitUpload}>
          <label className="fieldLabel" htmlFor="runName">OCR run</label>
          <input
            id="runName"
            value={runName}
            onChange={(event) => setRunName(event.target.value)}
            placeholder="Tên lần OCR"
          />
          <label className="dropzone">
            <Upload size={22} />
            <strong>{files.length ? `${files.length} file selected` : "Upload documents"}</strong>
            <span>Images, PDF, DOCX, XLSX, CSV, TXT</span>
            <input multiple type="file" onChange={onFileChange} />
          </label>
          <button disabled={!files.length || uploading} className="primaryButton">
            {uploading ? <Loader2 size={18} className="spin" /> : <Plus size={18} />}
            Start OCR
          </button>
        </form>

        {error && <div className="errorBox">{error}</div>}

        <div className="sidebarHeader">
          <span>OCR runs</span>
          <button className="iconButton" title="Refresh" onClick={() => loadBatches().catch((err) => setError(err.message))}>
            <RefreshCw size={16} />
          </button>
        </div>

        <div className="batchList">
          {batches.map((item) => (
            <button
              key={item.id}
              className={`batchItem ${item.id === selectedBatchId ? "active" : ""}`}
              onClick={() => setSelectedBatchId(item.id)}
            >
              <span className="batchTitle">{item.name}</span>
              <span className="batchMeta">
                {item.completed}/{item.total} done
                {item.failed ? `, ${item.failed} failed` : ""}
              </span>
              <StatusPill status={item.status} />
            </button>
          ))}
          {!batches.length && <div className="emptyState">No OCR runs yet.</div>}
        </div>
      </aside>

      <section className="workspace">
        <header className="topbar">
          <div>
            <h2>{batch?.name ?? "No OCR run selected"}</h2>
            <p>{batch ? `${batch.total} documents • updated ${formatDate(batch.updated_at)}` : "Upload files to start a new run."}</p>
          </div>
          {batch && <StatusPill status={batch.status} />}
        </header>

        <div className="contentGrid">
          <section className="documentList">
            <div className="sectionHeader">Documents</div>
            {batch?.documents.map((doc) => (
              <button
                key={doc.id}
                className={`documentItem ${doc.id === selectedDocument?.id ? "active" : ""}`}
                onClick={() => setSelectedDocumentId(doc.id)}
              >
                <FileText size={18} />
                <span>
                  <strong>{doc.filename}</strong>
                  <small>{doc.mime_type}</small>
                </span>
                <StatusPill status={doc.status} />
              </button>
            ))}
            {!batch?.documents.length && <div className="emptyState">No documents in this run.</div>}
          </section>

          <section className="viewer">
            <div className="viewerHeader">
              <div>
                <h3>{selectedDocument?.filename ?? "Document"}</h3>
                {selectedDocument && <StatusPill status={selectedDocument.status} />}
              </div>
              <div className="viewerActions">
                <div className="segmented">
                  <button className={tab === "preview" ? "selected" : ""} onClick={() => setTab("preview")}>
                    <Eye size={16} />
                    Preview
                  </button>
                  <button className={tab === "markdown" ? "selected" : ""} onClick={() => setTab("markdown")}>
                    <FileText size={16} />
                    Markdown
                  </button>
                </div>
                {selectedDocument && (
                  <a className="iconButton" title="Download Markdown" href={`${API_BASE}/api/documents/${selectedDocument.id}/download`}>
                    <Download size={16} />
                  </a>
                )}
              </div>
            </div>

            {selectedDocument?.status === "failed" && <div className="errorBox">{selectedDocument.error}</div>}
            {selectedDocument?.status === "processing" && (
              <div className="processingState">
                <Loader2 size={26} className="spin" />
                OCR is running for this document.
              </div>
            )}
            {selectedDocument?.status === "queued" && (
              <div className="processingState">
                <Clock3 size={26} />
                Waiting in queue.
              </div>
            )}
            {selectedDocument?.status === "completed" && (
              tab === "markdown" ? (
                <pre className="markdownSource">{selectedDocument.markdown}</pre>
              ) : (
                <article className="markdownPreview">
                  <Markdown remarkPlugins={[remarkGfm]} rehypePlugins={[rehypeRaw]}>
                    {selectedDocument.markdown}
                  </Markdown>
                </article>
              )
            )}
            {!selectedDocument && <div className="processingState">Select or upload a document.</div>}
          </section>
        </div>
      </section>
    </main>
  );
}

ReactDOM.createRoot(document.getElementById("root")!).render(<App />);
