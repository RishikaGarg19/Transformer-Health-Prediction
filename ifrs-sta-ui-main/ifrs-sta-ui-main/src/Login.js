import React, { useState } from "react";

import './Login.css';
import Parent from './Parent';

import { useAuth } from "./AuthProvider";

function Login() {
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");

  const auth = useAuth();

  const handleSubmit = (e) => {
    e.preventDefault();
    if (username !== "" && password !== "") {
      auth.loginAction(username, password);
      return;
    }
    alert("Please enter a valid username and password!");
  };

  const body = (
    <main className="login-content">
      <div className="info">
        <h1>IFRS</h1>
        <p>
        Industry-specific customized solutions designed to work across platforms. They integrate consulting, systems, partner components, and reference architecture, supported by OEM and hyperscaler infrastructure. Emphasizing reusability via our Enterprise AI Foundry, with a focus on driving business outcomes.        </p>
      </div>
      <div className="login">
        <div className="login-header"><h2>Login</h2></div>
        <form onSubmit={handleSubmit}>
          <input
            type="text"
            placeholder="you@example.com"
            value={username}
            onChange={(e) => setUsername(e.target.value)}
          />
          <input
            type="password"
            placeholder="At least 8 characters"
            value={password}
            onChange={(e) => setPassword(e.target.value)}
          />
          <a className="forgot" href="#forgot-password">Forget password?</a>
          <button className="submit" type="submit"> Login </button>
          <div className="checkbox">
            <input className="box" type="checkbox" id="terms" />
            <label htmlFor="terms">
              I have read HCL Technologies’ <a href="#privacy-policy">Privacy Policy</a> and agree to the terms and conditions.
            </label>
          </div>
        </form>
      </div>
    </main>
  );

  return <Parent content={body} />;
}

export default Login;
