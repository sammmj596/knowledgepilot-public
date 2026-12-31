const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const { webcrypto } = require('node:crypto');
const ts = require('typescript');

const source = ts.transpileModule(
  fs.readFileSync(require('node:path').join(__dirname, '../src/auth.ts'), 'utf8')
    .replaceAll('import.meta.env', 'globalThis.__env'),
  { compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022 } },
).outputText;

function fixture(query = '', stored = {}, fetcher = async () => { throw Error('unexpected fetch'); }) {
  const values = new Map(Object.entries(stored));
  const sessionStorage = {getItem: key => values.get(key) ?? null,
    setItem: (key,value) => values.set(key,value), removeItem: key => values.delete(key)};
  const target = new EventTarget();
  let redirect;
  let replaced;
  const calls = [];
  const context = {
    exports: {}, __env: {VITE_COGNITO_DOMAIN: 'https://login.example.com', VITE_COGNITO_CLIENT_ID:'client'},
    URL, URLSearchParams, Headers, TextEncoder, crypto:webcrypto, btoa, Event, sessionStorage,
    window: {location: {origin:'https://app.example.com', pathname:'/', search:query,
      assign:url => { redirect=String(url); }},
      dispatchEvent: event => target.dispatchEvent(event)},
    history:{replaceState:(_state,_title,url) => { replaced=url; }},
    fetch:async (...args) => { calls.push(args); return fetcher(...args); },
  };
  vm.runInNewContext(source, context);
  return {auth:context.exports, values, calls, target, get redirect(){return redirect;}, get replaced(){return replaced;}};
}
const pending = JSON.stringify({state:'expected',verifier:'secret-verifier',startedAt:Date.now()});
const session = JSON.stringify({accessToken:'access',expiresAt:Date.now()+300000});

test('sign in uses random state, S256 PKCE, and no secret', async () => {
  const f=fixture(); await f.auth.signIn();
  const url=new URL(f.redirect);
  const saved=JSON.parse(f.values.get('knowledgepilot.login'));
  assert.equal(url.pathname,'/oauth2/authorize');
  assert.equal(url.searchParams.get('state'),saved.state);
  assert.equal(url.searchParams.get('code_challenge_method'),'S256');
  assert.equal(url.searchParams.get('redirect_uri'),'https://app.example.com/');
  assert(!url.searchParams.has('client_secret'));
  assert(saved.verifier.length>=43);
});

test('wrong callback state rejects before any token request', async () => {
  const f=fixture('?code=code&state=wrong',{'knowledgepilot.login':pending});
  await assert.rejects(f.auth.initializeSession(), /could not be verified/);
  assert.equal(f.calls.length,0);
  assert.equal(f.values.has('knowledgepilot.login'),false);
  assert.equal(f.replaced,'/');
});

test('valid callback exchanges only once, sends verifier, stores no refresh token', async () => {
  const f=fixture('?code=code&state=expected',{'knowledgepilot.login':pending}, async () => ({ok:true,json:async()=>({access_token:'access',token_type:'Bearer',expires_in:300,refresh_token:'do-not-store'})}));
  const [a,b]=await Promise.all([f.auth.initializeSession(),f.auth.initializeSession()]);
  assert.equal(a.accessToken,b.accessToken);
  assert.equal(f.calls.length,1);
  assert.equal(f.calls[0][1].body.get('code_verifier'),'secret-verifier');
  assert(!f.values.get('knowledgepilot.session').includes('do-not-store'));
});

test('missing session prevents protected calls', async () => {
  const f=fixture();
  await assert.rejects(f.auth.apiFetch('/api/ingest/jobs'),/session expired/);
  assert.equal(f.calls.length,0);
});

test('API requests include bearer token and 401 clears session', async () => {
  const f=fixture('',{'knowledgepilot.session':session},async()=>({status:401}));
  let changed=false;f.target.addEventListener('knowledgepilot-auth-change',()=>{changed=true;});
  await assert.rejects(f.auth.apiFetch('/api/chat/stream',{method:'POST'}),/session expired/);
  assert.equal(f.calls[0][1].headers.get('Authorization'),'Bearer access');
  assert.equal(f.values.has('knowledgepilot.session'),false);
  assert(changed);
});

test('expired token is discarded', () => {
  const f=fixture('',{'knowledgepilot.session':JSON.stringify({accessToken:'expired',expiresAt:0})});
  assert.equal(f.auth.getSession(),null);
});

test('expiry cleanup notifies the UI while stale cleanup preserves a newer login', () => {
  const f=fixture('',{'knowledgepilot.session':JSON.stringify({accessToken:'expired',expiresAt:0})});
  let changes=0;
  f.target.addEventListener('knowledgepilot-auth-change',()=>{changes++;});
  f.auth.clearSession('expired');
  assert.equal(changes,1);
  assert.equal(f.values.has('knowledgepilot.session'),false);
  f.values.set('knowledgepilot.session',session);
  f.auth.clearSession('expired');
  assert.equal(JSON.parse(f.values.get('knowledgepilot.session')).accessToken,'access');
  assert.equal(changes,1);
});

test('sign out clears local session and redirects through Cognito logout', () => {
  const f=fixture('',{'knowledgepilot.session':session});f.auth.signOut();
  assert.equal(f.values.has('knowledgepilot.session'),false);
  assert.equal(new URL(f.redirect).pathname,'/logout');
  assert.equal(new URL(f.redirect).searchParams.get('logout_uri'),'https://app.example.com/');
});
