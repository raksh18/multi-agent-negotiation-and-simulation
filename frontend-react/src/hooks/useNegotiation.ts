import { useCallback, useEffect, useRef, useState } from 'react';
import { wsUrl } from '../lib/api';
import type { Action, ClientEvent, Metrics, Offer, ServerEvent, SessionStatus, Turn } from '../types';

export type RunState = 'connecting' | 'running' | 'awaiting_human' | 'finished' | 'error';

export interface NegotiationState {
  runState: RunState;
  turns: Turn[];
  metrics: Metrics | null;
  thinkingAgentId: string | null;
  awaitingAgentId: string | null;
  deadlockMessage: string | null;
  finalStatus: SessionStatus | null;
  error: string | null;
  humanTurnPending: boolean;
}

interface PendingHumanAction {
  event: Extract<ClientEvent, { type: 'human_turn' }>;
  agentId: string;
  sentConnection: number;
}

const initial: NegotiationState = {
  runState: 'connecting', turns: [], metrics: null, thinkingAgentId: null,
  awaitingAgentId: null, deadlockMessage: null, finalStatus: null, error: null,
  humanTurnPending: false,
};

/** Owns and reconnects the WebSocket, replaying/deduplicating history by event timestamp. */
export function useNegotiation(sessionId: string) {
  const [state, setState] = useState<NegotiationState>(initial);
  const socketRef = useRef<WebSocket | null>(null);
  const pendingAction = useRef<PendingHumanAction | null>(null);
  const awaitingAgent = useRef<string | null>(null);
  const connectionNumber = useRef(0);

  useEffect(() => {
    let disposed = false;
    let fatal = false;
    let finished = false;
    let retryTimer: number | undefined;
    let retries = 0;

    pendingAction.current = null;
    awaitingAgent.current = null;
    connectionNumber.current = 0;
    setState(initial);

    const connect = () => {
      if (disposed || fatal || finished) return;
      const connection = ++connectionNumber.current;
      let ws: WebSocket;
      try {
        ws = new WebSocket(wsUrl(sessionId));
      } catch {
        scheduleReconnect();
        return;
      }
      socketRef.current = ws;

      ws.onopen = () => {
        retries = 0;
        const msg: ClientEvent = { type: 'start' };
        ws.send(JSON.stringify(msg));
        setState((s) => ({ ...s, runState: 'running', error: null }));
      };

      ws.onmessage = (e) => {
        let ev: ServerEvent;
        try { ev = JSON.parse(e.data) as ServerEvent; } catch { return; }
        if (ev.type === 'finished') {
          finished = true;
          pendingAction.current = null;
          awaitingAgent.current = null;
        } else if (ev.type === 'thinking') {
          awaitingAgent.current = null;
        } else if (ev.type === 'turn') {
          if (pendingAction.current?.event.client_action_id === ev.turn.client_action_id) {
            pendingAction.current = null;
          }
        } else if (ev.type === 'awaiting_human') {
          awaitingAgent.current = ev.agent_id;
          const pending = pendingAction.current;
          if (pending?.agentId === ev.agent_id && pending.sentConnection !== connection && ws.readyState === WebSocket.OPEN) {
            pending.sentConnection = connection;
            ws.send(JSON.stringify(pending.event));
          }
        } else if (ev.type === 'error') {
          if (ev.recoverable) {
            pendingAction.current = null;
            awaitingAgent.current = ev.agent_id ?? awaitingAgent.current;
          } else {
            fatal = true;
            pendingAction.current = null;
          }
        }
        setState((s) => {
          switch (ev.type) {
            case 'thinking':
              return { ...s, runState: 'running', thinkingAgentId: ev.agent_id, awaitingAgentId: null, error: null };
            case 'turn': {
              const duplicate = s.turns.some((turn) =>
                turn.timestamp === ev.turn.timestamp ||
                (ev.turn.client_action_id && turn.client_action_id === ev.turn.client_action_id),
              );
              return {
                ...s,
                runState: 'running',
                turns: duplicate ? s.turns : [...s.turns, ev.turn],
                thinkingAgentId: null,
                humanTurnPending: Boolean(pendingAction.current),
                error: null,
              };
            }
            case 'metrics':
              return { ...s, metrics: ev.metrics };
            case 'awaiting_human': {
              return { ...s, runState: 'awaiting_human', awaitingAgentId: ev.agent_id, thinkingAgentId: null, error: null };
            }
            case 'deadlock':
              return { ...s, deadlockMessage: ev.message };
            case 'finished':
              return { ...s, runState: 'finished', finalStatus: ev.status, thinkingAgentId: null, awaitingAgentId: null, humanTurnPending: false };
            case 'error':
              if (ev.recoverable) {
                return {
                  ...s,
                  runState: 'awaiting_human',
                  awaitingAgentId: ev.agent_id ?? s.awaitingAgentId,
                  humanTurnPending: false,
                  error: ev.message,
                };
              }
              return { ...s, runState: 'error', error: ev.message, thinkingAgentId: null, humanTurnPending: false };
            default:
              return s;
          }
        });
      };

      ws.onerror = () => {
        // Browsers provide no useful error detail. onclose decides whether to retry.
      };
      ws.onclose = (event) => {
        if (disposed || finished || fatal) return;
        if ([4400, 4404, 4409].includes(event.code)) {
          fatal = true;
          setState((s) => ({ ...s, runState: 'error', error: `WebSocket closed (${event.code}).` }));
          return;
        }
        scheduleReconnect();
      };
    };

    const scheduleReconnect = () => {
      if (disposed || fatal || finished || retryTimer !== undefined) return;
      const delay = Math.min(500 * (2 ** retries), 10000);
      retries += 1;
      setState((s) => ({
        ...s,
        runState: 'connecting',
        error: 'Connection to the server was lost. Reconnecting…',
      }));
      retryTimer = window.setTimeout(() => {
        retryTimer = undefined;
        connect();
      }, delay);
    };

    connect();
    return () => {
      disposed = true;
      if (retryTimer !== undefined) window.clearTimeout(retryTimer);
      const ws = socketRef.current;
      socketRef.current = null;
      if (ws) { ws.onclose = null; ws.onerror = null; ws.close(); }
      pendingAction.current = null;
      awaitingAgent.current = null;
    };
  }, [sessionId]);

  const sendHumanTurn = useCallback((action: Action, message: string, offer: Offer | null) => {
    const ws = socketRef.current;
    const agentId = awaitingAgent.current;
    if (!ws || ws.readyState !== WebSocket.OPEN || !agentId || pendingAction.current) return false;

    const event: Extract<ClientEvent, { type: 'human_turn' }> = {
      type: 'human_turn',
      client_action_id: crypto.randomUUID(),
      action,
      message,
      offer,
    };
    const pending: PendingHumanAction = { event, agentId, sentConnection: connectionNumber.current };
    pendingAction.current = pending;
    try {
      ws.send(JSON.stringify(event));
      setState((s) => ({ ...s, humanTurnPending: true, error: null }));
      return true;
    } catch {
      pendingAction.current = null;
      return false;
    }
  }, []);

  return { ...state, sendHumanTurn };
}
