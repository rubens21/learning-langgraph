const { DirectoryLoader } = require("@langchain/classic/document_loaders/fs/directory");
const { TextLoader } = require("@langchain/classic/document_loaders/fs/text");
const { Chroma } = require("@langchain/community/vectorstores/chroma");
const { OllamaEmbeddings } = require("@langchain/ollama");
const { RecursiveCharacterTextSplitter } = require("@langchain/textsplitters");

async function main() {
  const loader = new DirectoryLoader("./docs", {
    ".md": (path) => new TextLoader(path),
  });

  const docs = await loader.load();
  console.log(`Loaded ${docs.length} markdown documents.`);

  const splitter = new RecursiveCharacterTextSplitter({
    chunkSize: 500,
    chunkOverlap: 50,
  });
  const chunks = await splitter.splitDocuments(docs);
  console.log(`Created ${chunks.length} chunks.`);

  const embeddings = new OllamaEmbeddings({
    model: "nomic-embed-text",
    baseUrl: process.env.OLLAMA_BASE_URL || "http://localhost:11434",
  });

  const chromaUrl = process.env.CHROMA_URL;
  if (!chromaUrl) {
    throw new Error("CHROMA_URL environment variable is required.");
  }

  await Chroma.fromDocuments(chunks, embeddings, {
    collectionName: "lugo-docs",
    url: chromaUrl,
  });

  console.log("Ingestion complete: documents indexed into Chroma.");
}

main().catch((error) => {
  console.error("Ingestion failed:", error);
  process.exit(1);
});
