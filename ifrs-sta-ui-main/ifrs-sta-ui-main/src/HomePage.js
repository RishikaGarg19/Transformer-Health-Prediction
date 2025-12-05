import React from "react";

import './HomePage.css';
import Parent from './Parent';
import IndustryTileItem from "./IndustryTileItem";
import SolutionTileItem from "./SolutionTileItem";

import automotive from './tile-images/automotive.png';
import aerospace from './tile-images/aerospace.png';
import energy from './tile-images/energy.png';
import manufacturing from './tile-images/manufacturing.png';
import oil from './tile-images/oil.png';
import travel from './tile-images/travel.png';

import { useAuthUser } from "./AuthProvider";

function HomePage() {
    const user = useAuthUser();

    const industryTiles = [
        <IndustryTileItem img={ automotive } title={ "Automative" }/>,
        <IndustryTileItem img={ aerospace } title={ "Aerospace & Defence" }/>,
        <IndustryTileItem img={ energy } title={ "Energy & Utilities" }/>,
        <IndustryTileItem img={ manufacturing } title={ "Manufacturing" }/>,
        <IndustryTileItem img={ oil } title={ "Oil & Gas" }/>,
        <IndustryTileItem img={ travel } title={ "Travel, Transportation, Logistics & Hospitality" }/>
    ];

    const solutionTiles = [
        <SolutionTileItem id= {"demandPlanner"} title={ "Demand Planner" } navigateTo={"/upload"} content={ "Leverage historical data, weather impact, social media sentiment to provide intelligence in planning & scheduling." }/>,
        <SolutionTileItem id= {"riskManagement"} title={ "Operations (Asset Health)" } navigateTo={"/chat"} content={ "Perform predictive maintenance, quality control, remote monitoring, environmental compliance, fleet and inventory management, component tracking and maintenance scheduling.​" }/>,
        <SolutionTileItem id= {"inventoryManagement"} title={ "Inventory Management" } navigateTo={"/upload"} content={ "Predict reorder quantities, determine inventory sources and align to warehouse capacities and factor in planned consumption and market pricing for inventory.​" }/>
    ]

    const body = (
        <main className="homepage-content">
            <div className="header">
                <h2>Empowering Industries with Intelligent, Repeatable Solutions</h2>
                <h4>At IFRS, we specialize in bridging advanced AI with deep domain expertise to deliver meaningful business impact.</h4>
            </div>
            <div className="industries-container">
                { industryTiles.map(tile => tile) }
            </div>
            <div className="header">
                <h2>Transform Supply Chains, Streamline Operations, and Manage Risks Proactively</h2>
                <h4>Our specialized solutions address the toughest operational and strategic challenges. By combining machine learning, process automation, and human expertise, IFRS empowers organizations to plan smarter, adapt quicker, and thrive in rapidly changing markets.</h4>
            </div>
            <div className="solutions-container">
                { solutionTiles.filter(t => user.bots.includes(t.props.id)).map(tile => tile) }
            </div>
        </main>
    );

    return <Parent content = { body } />;
}

export default HomePage;
