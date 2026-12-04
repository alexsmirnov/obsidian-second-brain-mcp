import { createInterface } from 'node:readline';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';

const [vendor, port] = process.argv.slice(2);
const { default: WebSocket } = await import(pathToFileURL(join(vendor, 'node_modules/ws/wrapper.mjs')));
const { BridgeChannel, createResponse, createError, importBridgeKey } = await import(
  pathToFileURL(join(vendor, 'packages/shared/dist/index.js'))
);
const key = await importBridgeKey(process.env.WEBCLAW_BRIDGE_KEY);
const socket = new WebSocket(`ws://127.0.0.1:${port}`, {
  origin: 'chrome-extension://aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',
});
socket.binaryType = 'arraybuffer';
const input = createInterface({ input: process.stdin });
input.on('close', () => socket.close());
socket.once('close', () => { console.log('closed'); input.close(); });
socket.once('error', (error) => { console.error(error.message); });

socket.once('open', () => {
  const channel = new BridgeChannel({
    role: 'extension', key,
    send: (frame) => socket.send(frame),
    close: () => socket.close(),
    onReady: () => console.log('paired'),
    onMessage: ({ id, method }) => {
      if (method === 'waitForNavigation') {
        console.log('waiting');
        return;
      }
      if (method === 'navigate') {
        channel.send(createError(id, method, 'TEST_ERROR', 'Test navigation failed'));
        return;
      }
      const payload = {
        listTabs: { tabs: [{ tabId: 7, title: 'Test tab', url: 'https://example.test/', active: true }] },
        screenshot: { dataUrl: 'data:image/png;base64,cG5n', tabId: 7 },
      }[method];
      channel.send(createResponse(id, method, payload));
    },
  });
  socket.addEventListener('message', ({ data }) => channel.receive(data));
  socket.once('close', () => channel.dispose());
});
