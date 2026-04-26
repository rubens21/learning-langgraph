import { END, MessagesAnnotation, START, StateGraph, interrupt } from '@langchain/langgraph';
import { PostgresSaver } from '@langchain/langgraph-checkpoint-postgres';
import { ChatOllama } from '@langchain/ollama';
import { HumanMessage } from '@langchain/core/messages';

const model = new ChatOllama({
    model: 'llama3.1',
    baseUrl: process.env.OLLAMA_BASE_URL,
});

async function draftResponse(state) {
    const response = await model.invoke(state.messages);
    // Pause here and expose the draft to the human reviewer.
    // interrupt() throws internally — LangGraph catches it and saves state.
    interrupt({ draft: response.content });
}

async function finalizeResponse(state) {
    // When resumed, the last message is the human approval/edit.
    // Nothing left to do — just end.
    return {};
}

const workflow = new StateGraph(MessagesAnnotation)
    .addNode('draft', draftResponse)
    .addNode('finalize', finalizeResponse)
    .addEdge(START, 'draft')
    .addEdge('draft', 'finalize')
    .addEdge('finalize', END);

async function initGraph() {
    const checkpointer = PostgresSaver.fromConnString(process.env.DATABASE_URL);
    await checkpointer.setup();
    return workflow.compile({ checkpointer, interruptAfter: ['draft'] });
}

export const graph8Ready = initGraph();