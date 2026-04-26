import { END, MessagesAnnotation, START, StateGraph } from '@langchain/langgraph';
import { PostgresSaver } from '@langchain/langgraph-checkpoint-postgres';
import { ToolNode } from '@langchain/langgraph/prebuilt';
import { ChatOllama } from '@langchain/ollama';
import { calculatorTool, fileReaderTool, weatherTool } from './tools.js';

const tools = [weatherTool, calculatorTool, fileReaderTool];

const model = new ChatOllama({
  model: 'llama3.1',
  baseUrl: process.env.OLLAMA_BASE_URL,
}).bindTools(tools);

async function callModel(state) {
  const response = await model.invoke(state.messages);
  return { messages: [response] };
}

const toolNode = new ToolNode(tools);

function routeAfterModel(state) {
  const lastMessage = state.messages[state.messages.length - 1];
  return lastMessage?.tool_calls?.length ? 'tools' : END;
}

// Build the conversation workflow: start by calling the model, optionally run tools
// when the model requests them, then loop back to the model until no tool call remains.
const workflow = new StateGraph(MessagesAnnotation) // Creates a state graph keyed by message history.
  .addNode('call_model', callModel) // Registers the node that sends messages to the LLM.
  .addNode('tools', toolNode) // Registers the node that executes any requested tools.
  .addEdge(START, 'call_model') // Sets the initial transition from START to the model node.
  .addConditionalEdges('call_model', routeAfterModel, ['tools', END]) // Routes to tools if needed, otherwise ends.
  .addEdge('tools', 'call_model'); // Loops back so the model can use tool outputs in the next turn.

async function initGraph() {
  const checkpointer = PostgresSaver.fromConnString(process.env.DATABASE_URL);
  await checkpointer.setup();

  return workflow.compile({ checkpointer });
}

export const graphReady = initGraph();
