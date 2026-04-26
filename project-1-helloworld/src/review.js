import { HumanMessage } from '@langchain/core/messages';
import { graph8Ready } from './graph8.js';

export const pendingReviews = new Map();

function getLastInterruptValue(stateSnapshot) {
  const taskInterrupts = stateSnapshot?.tasks?.flatMap((task) => task.interrupts ?? []) ?? [];
  const rootInterrupts = stateSnapshot?.interrupts ?? [];
  const allInterrupts = [...taskInterrupts, ...rootInterrupts];
  const lastInterrupt = allInterrupts[allInterrupts.length - 1];
  return lastInterrupt?.value;
}

export async function startReview(threadId, userMessage) {
  const graph = await graph8Ready;

  await graph.invoke(
    { messages: [new HumanMessage(userMessage)] },
    { configurable: { thread_id: threadId } }
  );

  const state = await graph.getState({ configurable: { thread_id: threadId } });
  const interruptValue = getLastInterruptValue(state);
  const draft = interruptValue?.draft ?? '';

  pendingReviews.set(threadId, { draft });
}

export async function approveReview(threadId, approved) {
  const graph = await graph8Ready;
  void approved;

  const result = await graph.invoke(null, { configurable: { thread_id: threadId } });
  pendingReviews.delete(threadId);

  return result?.messages ?? [];
}
