import React from 'react';

const Sidebar = ({ currentPage, setCurrentPage }) => {
  const pages = [
    { name: 'Data Entry', icon: '📝' },
    { name: 'Data Upload', icon: '📁' },
    { name: 'Model Training', icon: '🤖' },
    { name: 'Predictions', icon: '🔮' },
    { name: 'Data Visualization', icon: '📈' }
  ];

  return (
    <div className="sidebar">
      <h5 className="text-center mb-4">🔢 ML Predictor</h5>
      <nav className="nav flex-column">
        {pages.map((page) => (
          <button
            key={page.name}
            className={`nav-link text-start ${currentPage === page.name ? 'active' : ''}`}
            onClick={() => setCurrentPage(page.name)}
          >
            <span className="me-2">{page.icon}</span>
            {page.name}
          </button>
        ))}
      </nav>
    </div>
  );
};

export default Sidebar;