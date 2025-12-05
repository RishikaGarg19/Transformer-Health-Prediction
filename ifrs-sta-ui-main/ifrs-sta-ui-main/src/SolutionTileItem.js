import React from "react";
import './SolutionTileItem.css';

import { useNavigate } from "react-router-dom";

function SolutionTileItem({ id, title, content, navigateTo }) {
    const navigate = useNavigate();

    const handleSubmit = (e) => {
        e.preventDefault();
        navigate(navigateTo);
    };

    return (
        <div class="solutiontileitem-content">
            <div className="title"><b>{title}</b></div>
            <div className="content"><b>{content}</b></div>
            <div className="submit">
                <form onSubmit={handleSubmit}>
                    <button className="submit" type="submit"> Select </button>
                </form>
            </div>
        </div>
    );
}

export default SolutionTileItem;
