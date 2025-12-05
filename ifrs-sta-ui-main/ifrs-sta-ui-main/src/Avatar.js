import React from "react";
import './Avatar.css';
import avatar from './avatar.svg';

import { useAuth } from "./AuthProvider";

function Avatar() {
  const auth = useAuth();

  const logout = () => {
    auth.logoutAction();
  }

  return (
    <div className="container">
      <div className="info">
        <b className="name"> {auth.user.name} </b>
        <b className="title">IFRS Sales Director</b>
      </div>
      <div onClick={logout}>
        <img src={avatar} className="avatar" alt="avatar" />
      </div>
    </div>
  );
};

export default Avatar;
