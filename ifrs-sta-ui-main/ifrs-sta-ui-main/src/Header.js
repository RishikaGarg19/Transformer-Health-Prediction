import React from 'react';
import './Header.css';
import Avatar from './Avatar';

import { useAuthUser } from "./AuthProvider";

const Header = () => {
    const user = useAuthUser();

    return (
        <header className="navbar">
            <div className="logo">
                <h1>IFRS</h1>
                <div className="overlay">Industry Focused Repeatable Solution</div>
            </div>
            <nav className="menu">
                <a href="#commitment">Our Commitment</a>
                <a href="#solutions">Solutions</a>
                <a href="#industries">Industries</a>
                <a href="#resources">Resources</a>
                <a href="#about">Where we are</a>
                <a href="#about-us">About us</a>
            </nav>
            <div>
                {user && <Avatar />}
            </div>
        </header>
    );
};

export default Header;
