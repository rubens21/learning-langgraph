const express = require("express");
const { ChatOllama } = require("@langchain/ollama");
const { HumanMessage, SystemMessage } = require("@langchain/core/messages");
const { ChatPromptTemplate } = require("@langchain/core/prompts");
const { StringOutputParser } = require("@langchain/core/output_parsers");
const { JsonOutputParser } = require("@langchain/core/output_parsers");

const app = express();
const PORT = 3000;
const model = new ChatOllama({
  baseUrl: process.env.OLLAMA_BASE_URL || "http://localhost:11434",
  model: "llama3",
});

app.use(express.json());

app.post("/chat", async (req, res) => {
  try {
    const { message } = req.body;
    const response = await model.invoke([
      new SystemMessage("You are a helpful assistant."),
      new HumanMessage(message),
    ]);

    const reply =
      typeof response.content === "string"
        ? response.content
        : JSON.stringify(response.content);

    res.json({ reply });
  } catch (error) {
    const errorMessage =
      error instanceof Error ? error.message : "Unknown error";
    res.status(500).json({ error: errorMessage });
  }
});

const analyzePrompt = ChatPromptTemplate.fromMessages([
  [
    "system",
    "You are a senior software engineer. Analyze the provided GitHub repository information and answer questions about it concisely and technically.",
  ],
  [
    "human",
    "Repository URL: {url}\n\nDescription: {description}\n\nQuestion: {question}",
  ],
]);
// This chain is lazy: it only describes execution and does nothing until .invoke() is called.
const analyzeChain = analyzePrompt.pipe(model).pipe(new StringOutputParser());
const analyzeJsonPrompt = ChatPromptTemplate.fromMessages([
  [
    "system",
    "You are a senior software engineer. Analyze the provided GitHub repository information and answer questions about it concisely and technically. Always respond with a valid JSON object only, no markdown, no explanation.",
  ],
  [
    "human",
    'Repository URL: {url}\n\nDescription: {description}\n\nQuestion: {question}\n\nRespond with this exact JSON shape: {{ "answer": "...", "confidence": "high|medium|low", "tags": ["..."] }}',
  ],
]);
const analyzeJsonChain = analyzeJsonPrompt
  .pipe(model)
  .pipe(new JsonOutputParser());

app.post("/analyze", async (req, res) => {
  try {
    const { url, description, question } = req.body;
    const result = await analyzeChain.invoke({ url, description, question });
    res.json({ reply: result });
  } catch (error) {
    const errorMessage =
      error instanceof Error ? error.message : "Unknown error";
    res.status(500).json({ error: errorMessage });
  }
});

app.post("/analyze-json", async (req, res) => {
  try {
    const { url, description, question } = req.body;
    const result = await analyzeJsonChain.invoke({ url, description, question });
    res.json(result);
  } catch (error) {
    const errorMessage =
      error instanceof Error ? error.message : "Unknown error";
    res.status(500).json({ error: errorMessage });
  }
});

app.listen(PORT, () => {
  console.log(`Server listening on port ${PORT}`);
});
