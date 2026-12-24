/**
 * Assistant Agent integration for MLflow UI.
 *
 * This module provides components for AI-powered assistant experience.
 */
import { lazy } from 'react';

export { AssistantProvider, useAssistant } from './AssistantContext';
// Keep the chat renderer and its Markdown/trace viewers out of the tracking app shell.
export const AssistantChatPanel = lazy(() =>
  import('./AssistantChatPanel').then((module) => ({ default: module.AssistantChatPanel })),
);
export {
  useCoverFloatingBottomObstructions,
  useRegisterFloatingObstruction,
  useFloatingObstructionWidth,
} from './useFloatingObstruction';
export { AssistantSparkleIcon } from './AssistantIconButton';
export {
  AssistantRouteContextProvider,
  useRegisterAssistantContext,
  useAssistantPageContext,
  useAssistantPageContextActions,
  useRegisterSelectedIds,
} from './AssistantPageContext';

export * from './AssistantService';

export type {
  ChatMessage,
  AssistantAgentState,
  AssistantAgentActions,
  AssistantAgentContextType,
  MessageRequest,
  KnownAssistantContext,
  AssistantContextKey,
} from './types';
