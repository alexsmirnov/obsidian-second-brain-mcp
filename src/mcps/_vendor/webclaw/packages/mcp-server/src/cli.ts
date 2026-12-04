import { StdioServerTransport } from '@modelcontextprotocol/sdk/server/stdio.js';
import { WEBSOCKET_DEFAULT_PORT, WEBSOCKET_PORT_ENV, WEBSOCKET_PORT_RANGE_SIZE } from 'webclaw-shared';
import { createWebClawServer } from './server.js';
import { WebSocketClient } from './ws-client.js';

const port = Number(process.env[WEBSOCKET_PORT_ENV] || WEBSOCKET_DEFAULT_PORT);
if (!Number.isInteger(port) || port < WEBSOCKET_DEFAULT_PORT ||
    port >= WEBSOCKET_DEFAULT_PORT + WEBSOCKET_PORT_RANGE_SIZE) {
  throw new Error('WEBCLAW_PORT is outside the extension port range');
}

const host = process.argv[2] === '0.0.0.0' ? '0.0.0.0' : '127.0.0.1';
const wsClient = await WebSocketClient.create(port, host);
const server = createWebClawServer({ wsClient });
const transport = new StdioServerTransport();

let closing = false;
async function close() {
  if (closing) return;
  closing = true;
  await wsClient.close();
  await server.close();
}

process.once('SIGTERM', close);
process.once('SIGINT', close);
process.stdin.once('end', close);
await server.connect(transport);
