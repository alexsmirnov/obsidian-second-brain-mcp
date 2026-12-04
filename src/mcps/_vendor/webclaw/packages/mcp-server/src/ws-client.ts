import { EventEmitter } from 'node:events';
import { WebSocketServer, WebSocket } from 'ws';
import type { VerifyClientCallbackSync } from 'ws';
import type { BridgeMessage, BridgeMethod } from 'webclaw-shared';
import {
  BRIDGE_KEY_NAME, BridgeChannel, createRequest, importBridgeKey, isBridgeMessage,
  OPERATION_TIMEOUTS,
} from 'webclaw-shared';

const ALLOWED_ORIGIN_SCHEMES = ['chrome-extension://', 'moz-extension://', 'safari-web-extension://'];
const ALLOWED_HOSTS = ['127.0.0.1', 'localhost', '[::1]'];

const verifyClient: VerifyClientCallbackSync = ({ origin, req }) => {
  const host = req.headers.host?.replace(/:\d+$/, '');
  return !!host && ALLOWED_HOSTS.includes(host) &&
    (!origin || ALLOWED_ORIGIN_SCHEMES.some((scheme) => origin.startsWith(scheme)));
};

interface PendingRequest {
  resolve: (value: BridgeMessage) => void;
  reject: (error: Error) => void;
  timer: ReturnType<typeof setTimeout>;
}

interface Connection {
  socket: WebSocket;
  channel: BridgeChannel;
  pending: Map<string, PendingRequest>;
}

export class WebSocketClient {
  private connection?: Connection;
  private readonly events = new EventEmitter();

  private constructor(
    private readonly wss: WebSocketServer, key: Awaited<ReturnType<typeof importBridgeKey>>,
  ) {
    wss.on('error', (error) => console.error('[WebClaw WS]', error.message));
    wss.on('connection', (socket) => {
      socket.binaryType = 'arraybuffer';
      const channel = new BridgeChannel({
        role: 'server', key,
        send: (data) => socket.send(data),
        close: () => socket.close(1008, 'Bridge authentication or frame verification failed'),
        onReady: () => {
          if (socket.readyState !== WebSocket.OPEN) return;
          const previous = this.connection;
          this.connection = connection;
          if (previous) {
            this.rejectPending(previous);
            previous.socket.close();
          }
          this.events.emit('connectionChanged', true);
        },
        onMessage: (message) => {
          if (this.connection !== connection || !isBridgeMessage(message) ||
              (message.type !== 'response' && message.type !== 'error')) return;
          const pending = connection.pending.get(message.id);
          if (!pending) return;
          clearTimeout(pending.timer);
          connection.pending.delete(message.id);
          pending.resolve(message);
        },
      });
      const connection: Connection = { socket, channel, pending: new Map() };
      socket.addEventListener('message', (event) => channel.receive(event.data));
      socket.on('error', () => socket.terminate());
      socket.on('close', () => {
        channel.dispose();
        this.rejectPending(connection);
        if (this.connection === connection) {
          this.connection = undefined;
          this.events.emit('connectionChanged', false);
        }
      });
    });
  }

  static async create(port: number, host: string): Promise<WebSocketClient> {
    const key = await importBridgeKey(process.env[BRIDGE_KEY_NAME]);
    const wss = new WebSocketServer({ port, host, verifyClient, maxPayload: 64 * 1024 * 1024 });
    await new Promise<void>((resolve, reject) => {
      wss.once('listening', resolve);
      wss.once('error', reject);
    });
    return new WebSocketClient(wss, key);
  }

  onConnectionChanged(listener: (connected: boolean) => void): void {
    this.events.on('connectionChanged', listener);
  }

  get connectionToken(): BridgeChannel | undefined {
    return this.connection?.channel;
  }

  async request(
    method: BridgeMethod,
    payload: unknown = {},
    timeoutMs = OPERATION_TIMEOUTS[method] ?? 60_000,
    token = this.connectionToken,
  ): Promise<BridgeMessage> {
    const connection = this.connection;
    if (!connection || connection.channel !== token || connection.socket.readyState !== WebSocket.OPEN) {
      throw new Error('WebClaw extension is not connected');
    }
    const request = createRequest(method, payload);
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        connection.pending.delete(request.id);
        reject(new Error(`WebClaw request ${method} timed out`));
      }, timeoutMs);
      connection.pending.set(request.id, { resolve, reject, timer });
      connection.channel.send(request);
    });
  }

  async close(): Promise<void> {
    for (const socket of this.wss.clients) socket.terminate();
    return new Promise((resolve, reject) => {
      this.wss.close((error) => error ? reject(error) : resolve());
    });
  }

  private rejectPending(connection: Connection): void {
    for (const pending of connection.pending.values()) {
      clearTimeout(pending.timer);
      pending.reject(new Error('WebClaw extension disconnected'));
    }
    connection.pending.clear();
  }
}
