import axios from "axios";

export const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL || "http://localhost:8001";

const client = axios.create({
  baseURL: API_BASE_URL,
  timeout: 120000,
});

export async function fetchHealth() {
  const { data } = await client.get("/health");
  return data;
}

export async function fetchDocuments() {
  const { data } = await client.get("/documents");
  return data.documents || [];
}

export async function deleteDocument(docId) {
  const { data } = await client.delete(`/documents/${docId}`);
  return data;
}

export async function clearDocuments() {
  const { data } = await client.delete("/documents");
  return data;
}

export async function uploadManual(file) {
  const formData = new FormData();
  formData.append("file", file);
  const { data } = await client.post("/upload", formData, {
    headers: { "Content-Type": "multipart/form-data" },
  });
  return data;
}

export async function queryManuals({ query, docId, imageFile }) {
  const formData = new FormData();
  formData.append("query", query);
  if (docId) {
    formData.append("doc_id", docId);
  }
  if (imageFile) {
    formData.append("image", imageFile);
  }
  const { data } = await client.post("/query", formData, {
    headers: { "Content-Type": "multipart/form-data" },
  });
  return data;
}

export async function runEvaluation(runFullAgent = false) {
  const { data } = await client.post("/eval", { run_full_agent: runFullAgent });
  return data;
}
