const fs = require('fs');
const crypto = require('crypto');
const directory = process.argv[2] || '/deploy';
const own = path => { if (process.getuid() === 0) fs.chownSync(path, 10001, 10001); };

let input = '';
process.stdin.on('data', chunk => { input += chunk; });
process.stdin.on('end', () => {
  const effective = Object.fromEntries(input.split('\n').filter(line => line.includes('=')).map(line => {
    const separator = line.indexOf('=');
    return [line.slice(0, separator), line.slice(separator + 1)];
  }));
  const envPath = `${directory}/.env`;
  const original = fs.readFileSync(envPath, 'utf8');
  const localOrigin = `http://localhost:${effective.KALOS_WEB_PORT || '3000'}`;
  const localGoogle = 'google-sign-in-not-configured';
  const googleLabel = '# Inert local value: Google sign-in is not configured.\n';
  let updated = original.replace(/^[ \t]*(?:export[ \t]+)?(GOOGLE_CLIENT_ID|GOOGLE_CLIENT_SECRET)[ \t]*=[ \t]*(?:'[ \t]*'|"[ \t]*")?[ \t]*(?:#.*)?\r?$/gm,
    (_, key) => `${googleLabel}${key}='${localGoogle}'`);
  updated = updated.replace(/^([ \t]*(?:export[ \t]+)?(?:BETTER_AUTH_URL|KALOS_PUBLIC_URL|KALOS_CORS_ORIGINS)[ \t]*=[ \t]*)(['"]?)(http:\/\/localhost:\d+)\2([ \t]*(?:#.*)?\r?)$/gm,
    (_, assignment, quote, origin, suffix) => `${assignment}${quote}${localOrigin}${quote}${suffix}`);
  const present = new Set([...original.matchAll(/^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=/gm)].map(match => match[1]));
  const secret = () => crypto.randomBytes(32).toString('hex');
  const privatePath = `${directory}/secrets/engine-jwt-ed25519.pem`;
  const kidPath = `${directory}/secrets/engine-kid`;
  const publicPath = `${directory}/engine-config/engine-jwks.json`;
  fs.mkdirSync(`${directory}/secrets`, { recursive: true });
  fs.mkdirSync(`${directory}/engine-config`, { recursive: true });
  let existingJwks;
  if (fs.existsSync(publicPath)) {
    try { existingJwks = JSON.parse(fs.readFileSync(publicPath, 'utf8')); } catch {}
  }
  if (!fs.existsSync(privatePath)) {
    if (fs.existsSync(publicPath)) throw new Error('Private key missing but JWKS exists; restore the matching private key or follow the local rotation procedure.');
    const { privateKey } = crypto.generateKeyPairSync('ed25519');
    fs.writeFileSync(privatePath, privateKey.export({ type: 'pkcs8', format: 'pem' }), { flag: 'wx', mode: 0o400 });
    own(privatePath);
  }
  const privateKey = crypto.createPrivateKey(fs.readFileSync(privatePath));
  if (privateKey.asymmetricKeyType !== 'ed25519') throw new Error('Engine signing key must be Ed25519.');
  const publicKey = crypto.createPublicKey(privateKey);
  const derivedKid = `local-${crypto.createHash('sha256').update(publicKey.export({ type: 'spki', format: 'der' })).digest('hex').slice(0, 16)}`;
  const storedKid = fs.existsSync(kidPath) ? fs.readFileSync(kidPath, 'utf8').trim() : undefined;
  const kid = effective.KALOS_ENGINE_JWT_KID || storedKid || existingJwks?.keys?.[0]?.kid || derivedKid;
  if (!/^[A-Za-z0-9._-]{1,64}$/.test(kid)) throw new Error('Engine signing KID must be 1-64 of [A-Za-z0-9._-].');
  if (storedKid && kid !== storedKid) throw new Error('Configured KID differs from stored signing identity; restore the matching configuration.');
  if (!fs.existsSync(kidPath)) fs.writeFileSync(kidPath, kid + '\n', { flag: 'wx' });
  const expectedJwks = { keys: [{ ...publicKey.export({ format: 'jwk' }), kid, alg: 'EdDSA', use: 'sig' }] };
  const existingKeys = existingJwks?.keys;
  const expectedKey = expectedJwks.keys[0];
  const matches = existingKeys?.length === 1 &&
    Object.keys(existingKeys[0] || {}).length === Object.keys(expectedKey).length &&
    Object.entries(expectedKey).every(([name, value]) => existingKeys[0][name] === value);
  if (!matches) {
    const temporary = `${publicPath}.${process.pid}.tmp`;
    fs.writeFileSync(temporary, JSON.stringify(expectedJwks) + '\n', { flag: 'wx', mode: 0o644 });
    fs.renameSync(temporary, publicPath);
  }
  const webConfig = `${directory}/web-config`;
  fs.mkdirSync(webConfig, { recursive: true, mode: 0o700 });
  own(webConfig);
  const tenantsPath = `${webConfig}/tenants.json`;
  if (!fs.existsSync(tenantsPath)) {
    fs.writeFileSync(tenantsPath, '{}\n', { flag: 'wx', mode: 0o600 });
    own(tenantsPath);
  }
  const token = effective.KALOS_ENGINE_TOKEN || secret();
  const defaults = {
    KALOS_ENGINE_JWT_KID: kid,
    KALOS_ANON_SALT: secret(), BETTER_AUTH_SECRET: secret(),
    BETTER_AUTH_URL: localOrigin, KALOS_PUBLIC_URL: localOrigin,
    KALOS_CORS_ORIGINS: localOrigin,
    GOOGLE_CLIENT_ID: localGoogle, GOOGLE_CLIENT_SECRET: localGoogle,
    AUTH_TRUSTED_PROXIES: 'none', AUTH_ACCEPT_NO_PROXY: '1',
    KALOS_TORCH_THREADS: '0', KALOS_ENGINE_CPUS: '0'
  };
  if (!present.has('KALOS_AUTH_TOKENS')) {
    defaults.KALOS_ENGINE_TOKEN = token;
    defaults.KALOS_AUTH_TOKENS = JSON.stringify([{ token_sha256: crypto.createHash('sha256').update(token).digest('hex'), subject: 'local-ops', tenant: 'local', scopes: ['read', 'write'], service_account: true }]);
  }
  const additions = Object.entries(defaults).filter(([key]) => !present.has(key));
  if (additions.length) updated += (updated && !updated.endsWith('\n') ? '\n' : '') + additions.map(([key, value]) => `${key.startsWith('GOOGLE_') ? googleLabel : ''}${key}='${value}'`).join('\n') + '\n';
  if (updated !== original) fs.writeFileSync(envPath, updated);
});
