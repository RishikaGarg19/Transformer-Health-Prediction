import './App.css';

import React, { useEffect } from "react";

import Login from './Login';
import HomePage from './HomePage'
import ChatBot from './ChatBot'
import IndustryUpload from './IndustryUpload'

import AuthProvider, { useAuth } from "./AuthProvider";
import PrivateRoute from "./PrivateRoute";

import { BrowserRouter as Router, Routes, Route } from 'react-router-dom';

function App() {
  const auth = useAuth();

  useEffect(() => {
    auth.reAuthAction();
  }, []);

  return (
    <div className="App">
          <Routes>
            <Route path="/login" element={<Login />} />

            <Route element={<PrivateRoute />}>
              <Route path="/" element={<HomePage />} />
            </Route>
            <Route element={<PrivateRoute />}>
              <Route path="/home" element={<HomePage />} />
            </Route>
            <Route element={<PrivateRoute />}>
              <Route path="/chat" element={<ChatBot />} />
            </Route>
            <Route element={<PrivateRoute />}>
              <Route path="/upload" element={<IndustryUpload />} />
            </Route>
          </Routes>
    </div>
  );
}

export default App;
