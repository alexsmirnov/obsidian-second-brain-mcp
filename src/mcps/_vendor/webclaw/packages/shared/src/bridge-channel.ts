/** Name used for the pairing key in the server environment and extension storage. */
export const BRIDGE_KEY_NAME = 'WEBCLAW_BRIDGE_KEY';

/** Import a 256-bit pairing key without exposing its bytes to callers. */
export function importBridgeKey(secret: unknown): Promise<CryptoKey> {
  if (typeof secret !== 'string' || !/^[0-9a-f]{64}$/i.test(secret)) {
    return Promise.reject(new Error(`${BRIDGE_KEY_NAME} must be a 64-character hex pairing key`));
  }
  const bytes = Uint8Array.from({ length: 32 }, (_, index) => parseInt(secret.slice(index * 2, index * 2 + 2), 16));
  return crypto.subtle.importKey('raw', bytes, 'AES-GCM', false, ['encrypt', 'decrypt']);
}

const CHALLENGE_BYTES = 32;
const IV_BYTES = 12;
const MAX_FRAME_BYTES = 64 * 1024 * 1024;
const encoder = new TextEncoder();
const decoder = new TextDecoder();

interface BridgeChannelOptions {
  role: 'extension' | 'server';
  key: CryptoKey;
  send: (data: Uint8Array<ArrayBuffer>) => void;
  close: () => void;
  onReady: () => void;
  onMessage: (message: unknown) => void;
}

/** A paired WebSocket session. Every encrypted frame binds the direction, session and sequence. */
export class BridgeChannel {
  private readonly challenge = crypto.getRandomValues(new Uint8Array(CHALLENGE_BYTES));
  private session?: Uint8Array<ArrayBuffer>;
  private ready = false;
  private disposed = false;
  private received = 0;
  private sent = 0;
  private queuedBytes = 0;
  private incoming = Promise.resolve();
  private outgoing = Promise.resolve();
  private readonly timer = setTimeout(() => this.fail(), 3_000);

  constructor(private readonly options: BridgeChannelOptions) {
    if (options.role === 'extension') options.send(this.challenge);
  }

  receive(data: unknown): void {
    if (this.disposed) return;
    if (!(data instanceof ArrayBuffer) || data.byteLength < IV_BYTES + 16 ||
        this.queuedBytes + data.byteLength > MAX_FRAME_BYTES) {
      this.fail();
      return;
    }
    this.queuedBytes += data.byteLength;
    this.incoming = this.incoming.then(async () => {
      if (this.disposed) return;
      if (!this.ready) {
        if (data.byteLength > 64) throw new Error('Invalid pairing frame length');
        await this.authenticate(data);
        return;
      }
      const from = this.options.role === 'server' ? 'extension' : 'server';
      const plaintext = await this.open(data, this.context(from, this.received++));
      if (!this.disposed) this.options.onMessage(JSON.parse(decoder.decode(plaintext)));
    }).catch(() => this.fail()).finally(() => { this.queuedBytes -= data.byteLength; });
  }

  send(message: unknown): void {
    if (!this.ready || this.disposed) return;
    this.outgoing = this.outgoing.then(async () => {
      if (this.disposed) return;
      const payload = encoder.encode(JSON.stringify(message));
      if (payload.byteLength + IV_BYTES + 16 > MAX_FRAME_BYTES) throw new Error('Bridge frame too large');
      const frame = await this.seal(payload, this.context(this.options.role, this.sent++));
      if (!this.disposed) this.options.send(frame);
    }).catch(() => this.fail());
  }

  dispose(): void {
    this.disposed = true;
    clearTimeout(this.timer);
  }

  private fail(): void {
    if (this.disposed) return;
    this.dispose();
    this.options.close();
  }

  private async authenticate(data: ArrayBuffer): Promise<void> {
    if (this.options.role === 'server' && !this.session) {
      if (data.byteLength !== CHALLENGE_BYTES) throw new Error('Invalid bridge challenge');
      const extensionNonce = new Uint8Array(data);
      this.session = join(extensionNonce, this.challenge);
      const proof = await this.seal(this.challenge, join(encoder.encode('webclaw:v1:proof'), extensionNonce));
      if (!this.disposed) this.options.send(proof);
      return;
    }

    if (this.options.role === 'extension' && !this.session) {
      const nonce = await this.open(data, join(encoder.encode('webclaw:v1:proof'), this.challenge));
      if (nonce.byteLength !== CHALLENGE_BYTES) throw new Error('Invalid server proof');
      this.session = join(this.challenge, new Uint8Array(nonce));
      const ready = await this.seal(new Uint8Array(), this.context('extension', this.sent++));
      if (this.disposed) return;
      this.options.send(ready);
      return;
    }

    const from = this.options.role === 'server' ? 'extension' : 'server';
    const ready = await this.open(data, this.context(from, this.received++));
    if (ready.byteLength !== 0) throw new Error('Invalid pairing confirmation');
    if (this.disposed) return;
    if (this.options.role === 'server') {
      const confirmed = await this.seal(new Uint8Array(), this.context('server', this.sent++));
      if (this.disposed) return;
      this.options.send(confirmed);
    }
    if (this.disposed) return;
    this.ready = true;
    clearTimeout(this.timer);
    this.options.onReady();
  }

  private context(role: BridgeChannelOptions['role'], sequence: number): Uint8Array<ArrayBuffer> {
    if (!this.session || !Number.isSafeInteger(sequence)) throw new Error('Invalid bridge session');
    return join(encoder.encode(`webclaw:v1:${role}:${sequence}:`), this.session);
  }

  private async seal(payload: Uint8Array<ArrayBuffer>, additionalData: Uint8Array<ArrayBuffer>) {
    const iv = crypto.getRandomValues(new Uint8Array(IV_BYTES));
    const ciphertext = await crypto.subtle.encrypt({ name: 'AES-GCM', iv, additionalData }, this.options.key, payload);
    return join(iv, new Uint8Array(ciphertext));
  }

  private open(frame: ArrayBuffer, additionalData: Uint8Array<ArrayBuffer>) {
    const bytes = new Uint8Array(frame);
    return crypto.subtle.decrypt({ name: 'AES-GCM', iv: bytes.subarray(0, IV_BYTES), additionalData }, this.options.key, bytes.subarray(IV_BYTES));
  }
}

function join(first: Uint8Array<ArrayBuffer>, second: Uint8Array<ArrayBuffer>): Uint8Array<ArrayBuffer> {
  const bytes = new Uint8Array(first.length + second.length);
  bytes.set(first);
  bytes.set(second, first.length);
  return bytes;
}
