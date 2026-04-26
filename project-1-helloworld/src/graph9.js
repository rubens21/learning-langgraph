import { Annotation, END, START, StateGraph } from '@langchain/langgraph';
import { PostgresSaver } from '@langchain/langgraph-checkpoint-postgres';
import { ChatOllama } from '@langchain/ollama';
import { HumanMessage } from '@langchain/core/messages';
import { webSearchTool } from './tools.js';

const model = new ChatOllama({
  model: 'llama3.1',
  baseUrl: process.env.OLLAMA_BASE_URL,
});

const ResearchState = Annotation.Root({
  topic: Annotation({
    default: () => '',
    reducer: (_, update) => update ?? '',
  }),
  searchResults: Annotation({
    default: () => '',
    reducer: (_, update) => update ?? '',
  }),
  summary: Annotation({
    default: () => '',
    reducer: (_, update) => update ?? '',
  }),
  feedback: Annotation({
    default: () => '',
    reducer: (_, update) => update ?? '',
  }),
  iterations: Annotation({
    default: () => 0,
    reducer: (_, update) => update ?? 0,
  }),
  done: Annotation({
    default: () => false,
    reducer: (_, update) => update ?? false,
  }),
});

async function searcher(state) {
  const toolResults = await webSearchTool.invoke({ query: state.topic });
  const response = await model.invoke([
    new HumanMessage(
      [
        `Topic: ${state.topic}`,
        `Previous search results: ${state.searchResults || '(none)'}`,
        `Tool results: ${toolResults}`,
        'Use the tool results and prior context to produce concise raw research findings.',
        'If details are missing, generate plausible mock findings clearly tied to the topic.',
      ].join('\n\n')
    ),
  ]);

  return { searchResults: response.content };
}

async function writer(state) {
  const response = await model.invoke([
    new HumanMessage(
      [
        `Topic: ${state.topic}`,
        `Research findings:\n${state.searchResults}`,
        'Write a clear 2-3 paragraph summary using only the findings above.',
      ].join('\n\n')
    ),
  ]);

  return { summary: response.content };
}

function parseSupervisorDecision(raw) {
  try {
    const parsed = JSON.parse(raw);
    const accepted = Boolean(parsed.accepted);
    const feedback = typeof parsed.feedback === 'string' ? parsed.feedback : '';
    return { accepted, feedback };
  } catch {
    const lowered = String(raw).toLowerCase();
    const accepted =
      lowered.includes('"accepted": true') ||
      lowered.includes('accepted: true') ||
      lowered.includes('accept');
    return { accepted, feedback: String(raw) };
  }
}

async function supervisor(state) {
  const response = await model.invoke([
    new HumanMessage(
      [
        `Topic: ${state.topic}`,
        `Current iterations: ${state.iterations}`,
        `Summary to review:\n${state.summary}`,
        'Evaluate quality and reply as strict JSON only:',
        '{"accepted": boolean, "feedback": "short feedback for improvements"}',
      ].join('\n\n')
    ),
  ]);

  const { accepted, feedback } = parseSupervisorDecision(String(response.content));

  if(accepted && Math.random() < 0.3) {
    return {
      done: false,
      feedback: 'Supervisor accepted the summary, but the topic is not clear enough.',
    };
  }
  if (accepted || state.iterations >= 3) {
    return {
      done: true,
      iterations: state.iterations,
      feedback: accepted ? 'Accepted by supervisor.' : feedback,
    };
  }

  return {
    done: false,
    iterations: state.iterations + 1,
    feedback,
  };
}

function routeAfterSupervisor(state) {
  return state.done ? END : 'searcher';
}

const workflow = new StateGraph(ResearchState)
  .addNode('searcher', searcher)
  .addNode('writer', writer)
  .addNode('supervisor', supervisor)
  .addEdge(START, 'searcher')
  .addEdge('searcher', 'writer')
  .addEdge('writer', 'supervisor')
  .addConditionalEdges('supervisor', routeAfterSupervisor, ['searcher', END]);

async function initGraph() {
  const checkpointer = PostgresSaver.fromConnString(process.env.DATABASE_URL);
  await checkpointer.setup();
  return workflow.compile({ checkpointer });
}

export const graph9Ready = initGraph();
