import React from 'react';
import './Parent.css';
import Header from './Header';

import { useAuthUser } from "./AuthProvider";

const Parent = ({ content }) => {
    const user = useAuthUser();

    return (
        <div>
            <div>
                <Header />
            </div>
            <div className="divider">
                {user ? <hr className="rounded" /> : <></>}
            </div>
            <div>
                {content}
            </div>
        </div>
    );
};

export default Parent;
