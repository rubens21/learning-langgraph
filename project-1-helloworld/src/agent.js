import { ChatOllama } from '@langchain/ollama';
import { createToolCallingAgent, AgentExecutor } from '@langchain/classic/agents';
import { ChatPromptTemplate, MessagesPlaceholder } from '@langchain/core/prompts';
import { weatherTool, calculatorTool, fileReaderTool } from './tools.js';

const tools = [weatherTool, calculatorTool, fileReaderTool];

const model = new ChatOllama({
  baseUrl: process.env.OLLAMA_BASE_URL,
  model: 'llama3.1',
});

// createToolCallingAgent requires this exact placeholder name
// Build a chat prompt from an ordered list of message templates.
const prompt = ChatPromptTemplate.fromMessages([
  // System instructions define global behavior and tell the model which tools exist.
  ['system', `You are a helpful assistant with access to tools.
Use tools when needed. Think step by step.
Available tools: get_weather, calculator, read_file.`],
  // Human template maps runtime user text into the prompt as {input}.
  ['human', '{input}'],
  // Scratchpad placeholder is where intermediate tool-call traces are injected between turns.
  new MessagesPlaceholder('agent_scratchpad'), // ← required: stores the think→act→observe trace
]);

const agent = createToolCallingAgent({ llm: model, tools, prompt });

export const agentExecutor = new AgentExecutor({
  agent,
  tools,
  verbose: true,       // logs the full ReAct trace to console — great for learning
  maxIterations: 5,    // safety cap: stop after 5 tool-call loops
  handleParsingErrors: true, // gracefully handle malformed tool JSON from model
});