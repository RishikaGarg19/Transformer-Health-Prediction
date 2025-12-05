import React from "react";
import './IndustryTileItem.css';

function IndustryTileItem({ img, title }) {
    return (
        <div className="tileitem-content">
            <img src={ img } className="tile-img" alt={ title } />
            <b className="title">{ title }</b>
        </div>
    );
}

export default IndustryTileItem;
