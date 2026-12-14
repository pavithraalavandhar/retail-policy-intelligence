import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { Auth0Provider } from '@auth0/auth0-react'
import './index.css'
import App from './App.tsx'

const domain = import.meta.env.VITE_AUTH0_DOMAIN?.replace(/^https?:\/\//i, '').replace(/\/+$/, '')
const clientId = import.meta.env.VITE_AUTH0_CLIENT_ID
const audience = import.meta.env.VITE_AUTH0_AUDIENCE

function AuthConfigurationMessage() {
  return <main className="auth-stage"><section className="auth-card"><div className="brand-mark">RP</div><div className="eyebrow">Retail Policy Intelligence</div><h1>Authentication setup required</h1><p>Set VITE_AUTH0_DOMAIN, VITE_AUTH0_CLIENT_ID, and VITE_AUTH0_AUDIENCE in frontend/.env, then restart the frontend.</p></section></main>
}

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    {domain && clientId && audience ? <Auth0Provider domain={domain} clientId={clientId} authorizationParams={{ redirect_uri: window.location.origin, audience, scope: 'openid profile email' }}><App /></Auth0Provider> : <AuthConfigurationMessage />}
  </StrictMode>,
)
